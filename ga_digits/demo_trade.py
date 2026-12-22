"""Demo trader: the live monitor's calls placed as DIGITMATCH 0 trades on a Deriv DEMO account.

Virtual money only. The script lists your Deriv accounts, uses the one whose account_type is
"demo", and stops if Deriv does not hand back a demo WebSocket. There is no switch for a real account.

    Put DERIV_DEMO_TOKEN=... and DERIV_APP_ID=... in the project's .env file (kept out of git),
    or set them in the environment; the token is never typed as an argument.
    python -m ga_digits.demo_trade --pick random
    python -m ga_digits.demo_trade --pick switch --minutes 60
    python -m ga_digits.demo_trade --pick W5       # one genome only (W5, w5 or 5 all work)
    python -m ga_digits.demo_trade --pick lead+vote --min-vote 1

How it trades. At the 4 that opens a batch, the frozen genomes make their calls (exactly as the
live monitor does). One genome is chosen to hold the seat for that batch:
  --pick random   a random genome each batch
  --pick switch   keep the genome while its last scored call was right; after a wrong call,
                  move to a genome whose last call was right (random among them; any other if none)
  --pick W5       always the same genome (any genome that bets "a 0": W2, W4 to W9)
  --pick lead     the locked 0s rule (data/lead_zeros.json): GO when 0s were common in the
                  4 batches before (zero_rate_k4 >= 0.105), else HOLD
  --pick vote     all genomes vote: each GO for "a 0" is +1, each GO for "no 0" is -1;
                  GO when the net vote is --min-vote (1) or more
  --pick lead+vote  GO only when both say GO
Only genomes that bet "a 0" are chosen, because DIGITMATCH 0 can only win on a 0.
If the chosen genome says GO, a 1-tick DIGITMATCH 0 contract is bought at every 4 in the batch,
so each stored digit (the tick after a 4) is one trade; HOLD means no trades that batch.

Stake: starts at --stake (0.40). After a batch whose trades all lost (no 0 in the batch), the
stake is multiplied by --multiplier (1.125); after a batch with a win it goes back to --stake.
Trading stops at --max-stake or once the session loss reaches --stop-loss.

Back-to-back failures. A traded batch fails when it has no 0 (every trade lost). The trader counts
failures in a row, prints the run as it grows, and at the end shows how often runs of each length
happened next to what chance gives for the failure rate seen in the session.

Every order, fill and settlement is written to data/demo/demo_<UTC>.csv. Each settlement also
records Deriv's exit-tick time next to the stored digit's tick, so you can check that a contract
bought at a 4 really settled on the digit that follows it.
"""
import argparse
import asyncio
import csv
import json
import os
import random
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from websockets.exceptions import ConnectionClosed

from .combine import call
from .config import BARRIER_DIGIT, BATCH_SIZE, DATA_DIR, ROOT, SYMBOL
from .filter import batch_label
from .live import (KEEP_ALIVE, STATUS, LiveMonitor, fill_gap, load_history, save_snapshot, say, tick_text,
                   utc_now)
from .scoring import BASE_RATE
from .watchlist import WATCHLIST_JSON, describe

DEMO_DIR = DATA_DIR / "demo"
API = "https://api.derivws.com/trading/v1/options"
PICKS = ("random", "switch")
RULE_PICKS = ("lead", "vote", "lead+vote")
LEAD_JSON = DATA_DIR / "lead_zeros.json"
DEMO_FIELDS = ["kind", "utc", "batch_id", "genome", "decision", "stake", "tick_epoch", "contract_id",
               "buy_price", "payout", "status", "profit", "exit_spot_time", "note"]


def load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines from .env into the environment; values already set win."""
    try:
        lines = open(path, encoding="utf-8-sig").read().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def normalize_pick(pick: str, rules) -> str:
    """'random', 'switch', 'lead', 'vote', 'lead+vote', or a genome name (W5, w5 and 5 all mean W5).
    Refuses 'no 0' genomes."""
    word = pick.strip()
    if word.lower() in PICKS + RULE_PICKS:
        return word.lower()
    name = "W" + word.upper().removeprefix("W")
    bets = {r["name"]: r["bet"] for r in rules}
    if name not in bets:
        raise ValueError(f"--pick {pick}: use random, switch, lead, vote, lead+vote or a genome name ({', '.join(bets)})")
    if bets[name] != "a 0":
        usable = ", ".join(n for n, b in bets.items() if b == "a 0")
        raise ValueError(f"--pick {pick}: {name} bets 'no 0', and DIGITMATCH 0 can only win on a 0, "
                         f"so {name} can never trade. Genomes that bet 'a 0': {usable}")
    return name


class Trader:
    """Chooses the genome, decides when to buy and what stake to use. No network here."""

    def __init__(self, rules, pick: str, stake: float, multiplier: float, max_stake: float,
                 stop_loss: float, rng=None, base: float = BASE_RATE, lead=None, min_vote: int = 1):
        pick = normalize_pick(pick, rules)
        self.seats = [r["name"] for r in rules if r["bet"] == "a 0"]
        if not self.seats:
            raise ValueError("no genome bets 'a 0'; DIGITMATCH 0 needs one")
        self.pick, self.base = pick, base
        self.base_stake, self.stake = stake, stake
        self.multiplier, self.max_stake, self.stop_loss = multiplier, max_stake, stop_loss
        self.rng = rng or random.Random()
        self.current = None              # genome holding the seat
        self.last_right = {}             # genome -> was its last scored GO call right
        self.calls = {}                  # batch id -> {genome: (decision, bet)}
        self.active = {}                 # batch id -> (genome, decision)
        self.trades = {}                 # batch id -> number of buys sent
        self.profit = 0.0                # settled profit this session
        self.stopped = None              # reason trading stopped
        self.lead, self.min_vote, self.why = lead, min_vote, ""
        if pick in ("lead", "lead+vote") and not lead:
            raise ValueError(f"--pick {pick} needs the locked rule ({LEAD_JSON.name})")
        self.fail_run = 0                # traded batches with no 0, in a row, up to now
        self.runs = []                   # finished runs of failures (lengths)
        self.traded = self.failed = 0    # traded batches, and those with no 0

    def choose(self) -> str:
        if self.pick not in PICKS:       # one fixed genome (rule picks never get here)
            return self.pick
        if self.pick == "random" or self.current is None:
            return self.rng.choice(self.seats)
        if self.last_right.get(self.current, True):
            return self.current
        others = [g for g in self.seats if g != self.current]
        winners = [g for g in others if self.last_right.get(g)]
        return self.rng.choice(winners or others or self.seats)

    @staticmethod
    def net_vote(calls: dict) -> int:
        """+1 for each genome saying GO "a 0", -1 for each saying GO "no 0"."""
        return sum((1 if bet == "a 0" else -1) for decision, bet in calls.values() if decision == "GO")

    def rule_decision(self, calls: dict, row) -> tuple[str, str]:
        """(decision, why) for the lead / vote picks."""
        parts, says = [], []
        if self.pick in ("lead", "lead+vote"):
            value = float(row[self.lead["feature"]]) if row else None
            ok = value is not None and value >= self.lead["threshold"]
            says.append(ok)
            parts.append(f"{self.lead['feature']} {'n/a' if value is None else f'{value:.3f}'}"
                         f" {'>=' if ok else '<'} {self.lead['threshold']}")
        if self.pick in ("vote", "lead+vote"):
            net = self.net_vote(calls)
            ok = net >= self.min_vote
            says.append(ok)
            parts.append(f"vote {net:+d} {'>=' if ok else '<'} {self.min_vote:+d}")
        return ("GO" if all(says) else "HOLD"), ", ".join(parts)

    def open_batch(self, batch_id: int, calls: dict, row=None):
        """Calls were just made for batch_id. Returns (genome, decision)."""
        self.calls[batch_id] = calls
        if self.pick in RULE_PICKS:
            self.current = self.pick.upper()
            decision, self.why = self.rule_decision(calls, row)
            self.active[batch_id] = (self.current, decision)
            return self.current, decision
        self.why = ""
        self.current = self.choose()
        decision = calls.get(self.current, ("HOLD", "a 0"))[0]
        self.active[batch_id] = (self.current, decision)
        return self.current, decision

    def should_buy(self, batch_id: int) -> bool:
        """A 4 just arrived and the next tick is a stored digit of batch_id."""
        if self.stopped:
            return False
        seat = self.active.get(batch_id)
        return bool(seat) and seat[1] == "GO"

    def bought(self, batch_id: int):
        self.trades[batch_id] = self.trades.get(batch_id, 0) + 1

    def money(self) -> float:
        return round(self.stake, 2)

    def close_batch(self, batch_id: int, digits) -> str:
        """The batch is complete: score every genome's call, then set the next stake."""
        y = batch_label(digits)
        for genome, (decision, bet) in self.calls.pop(batch_id, {}).items():
            if decision == "GO":
                self.last_right[genome] = call(1 if bet == "no 0" else -1, y, self.base)[0]
        self.active.pop(batch_id, None)
        trades = self.trades.pop(batch_id, 0)
        if not trades:
            return ""
        self.traded += 1
        if y == 1:   # no 0 in the batch: every trade lost
            self.failed += 1
            self.fail_run += 1
            self.stake *= self.multiplier
            note = (f"all {trades} trades lost; {self.fail_run} failed batch(es) in a row; "
                    f"next stake {self.money():.2f}")
        else:
            if self.fail_run:
                self.runs.append(self.fail_run)
            ended = f" (ends a run of {self.fail_run} failure(s))" if self.fail_run else ""
            self.fail_run = 0
            self.stake = self.base_stake
            note = f"{digits.count(0)} win(s) in {trades} trades{ended}; stake back to {self.money():.2f}"
        if self.money() > self.max_stake:
            self.stopped = f"next stake {self.money():.2f} is above --max-stake {self.max_stake:.2f}"
        return note

    def streak_report(self) -> list[str]:
        """Runs of failed batches in a row, next to what chance gives for the failure rate seen."""
        runs = self.runs + ([self.fail_run] if self.fail_run else [])
        if not self.traded:
            return ["No batch was traded."]
        q = self.failed / self.traded
        lines = [f"Traded batches: {self.traded}, failed (no 0): {self.failed} ({q:.1%}); "
                 f"longest run of failures: {max(runs, default=0)}"]
        for n in range(1, max(runs, default=0) + 1):
            seen = sum(r >= n for r in runs)
            # runs of at least n start where a failure follows a non-failure: about traded*(1-q)*q^n
            expected = self.traded * (1 - q) * q ** n if q < 1 else float("nan")
            lines.append(f"  runs of {n}+ failures in a row: {seen} (chance about {expected:.1f})")
        if self.fail_run:
            lines.append(f"  (the last run, {self.fail_run}, was still going when the session ended)")
        return lines

    def settled(self, profit: float):
        self.profit += profit
        if self.profit <= -self.stop_loss and not self.stopped:
            self.stopped = f"session loss {-self.profit:.2f} reached --stop-loss {self.stop_loss:.2f}"


# -- Deriv demo account ---------------------------------------------------------------------
def rest(method: str, path: str, token: str, app_id: str | None):
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if app_id:
        headers["Deriv-App-ID"] = app_id
    request = urllib.request.Request(API + path, method=method, headers=headers,
                                     data=b"{}" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", "replace")[:500].replace(token, "<token>")
        hints = {401: "the token was not accepted: check it is a personal access token for the new Deriv API "
                      "and that DERIV_APP_ID is set",
                 403: "the token lacks the 'trade' permission"}
        raise SystemExit(f"Deriv refused {method} {path}: HTTP {err.code}. Deriv says: {body or '(nothing)'}\n"
                         f"Likely cause: {hints.get(err.code, 'see the message above')}. "
                         f"App id sent: {'yes' if app_id else 'no (DERIV_APP_ID is empty)'}. Nothing was traded.")


def demo_socket_url(token: str, app_id: str | None):
    """The one-time WebSocket address of the demo account. Refuses anything that is not demo."""
    accounts = rest("GET", "/accounts", token, app_id).get("data", [])
    demo = [a for a in accounts if a.get("account_type") == "demo" and a.get("status", "active") == "active"]
    if not demo:
        raise SystemExit("No active demo account found for this token. Demo only: nothing was traded.")
    account = demo[0]
    url = rest("POST", f"/accounts/{account['account_id']}/otp", token, app_id)["data"]["url"]
    if "/ws/demo" not in url:
        raise SystemExit("Deriv did not return a demo WebSocket. Demo only: nothing was traded.")
    return url, account.get("currency", "USD"), account.get("balance")


async def run(monitor, trader, log, currency, token, app_id, stop_at):
    import websockets
    url, _, _ = demo_socket_url(token, app_id)
    req_id = 1
    orders = {}        # req_id -> (batch_id, genome, stake, tick epoch of the 4)
    contracts = {}     # contract_id -> order
    async with websockets.connect(url, ping_interval=20, max_size=2 ** 24) as ws:
        backlog = []
        await ws.send(json.dumps({"ticks": SYMBOL, "subscribe": 1, "req_id": req_id}))
        say("Connected to the DEMO account; listening to live ticks. Ctrl+C to stop.\n")
        last_ping = time.time()
        while time.time() < stop_at:
            if time.time() - last_ping > KEEP_ALIVE:
                await ws.send(json.dumps({"ping": 1}))
                last_ping = time.time()
            if backlog:
                message = backlog.pop(0)
            else:
                try:
                    message = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                except asyncio.TimeoutError:
                    raise ConnectionError("no ticks for 30 seconds")
            kind = message.get("msg_type")
            if kind == "buy":
                batch_id, genome, stake, epoch = orders.pop(message.get("req_id"), (None, "", 0, None))
                if "error" in message:
                    log.writerow({"kind": "rejected", "utc": utc_now(), "batch_id": batch_id,
                                  "genome": genome, "stake": stake, "tick_epoch": epoch,
                                  "note": message["error"].get("message")})
                    say(f"     buy rejected: {message['error'].get('message')}")
                    continue
                buy = message["buy"]
                contracts[buy["contract_id"]] = (batch_id, genome, stake, epoch)
                log.writerow({"kind": "filled", "utc": utc_now(), "batch_id": batch_id, "genome": genome,
                              "stake": stake, "tick_epoch": epoch, "contract_id": buy["contract_id"],
                              "buy_price": buy.get("buy_price"), "payout": buy.get("payout")})
                continue
            if kind == "proposal_open_contract":
                if "error" in message:
                    say(f"     contract update failed: {message['error'].get('message')}")
                    continue
                poc = message.get("proposal_open_contract") or {}
                if not poc.get("is_sold") or poc.get("contract_id") not in contracts:
                    continue
                batch_id, genome, stake, epoch = contracts.pop(poc["contract_id"])
                profit = float(poc.get("profit", 0))
                trader.settled(profit)
                log.writerow({"kind": "settled", "utc": utc_now(), "batch_id": batch_id, "genome": genome,
                              "stake": stake, "tick_epoch": epoch, "contract_id": poc["contract_id"],
                              "buy_price": poc.get("buy_price"), "payout": poc.get("payout"),
                              "status": poc.get("status"), "profit": profit,
                              "exit_spot_time": poc.get("exit_spot_time")})
                say(f"     contract {poc['contract_id']}: {poc.get('status')} {profit:+.2f} "
                      f"(session {trader.profit:+.2f} {currency})")
                if trader.stopped:
                    say(f"TRADING STOPPED: {trader.stopped}. Still watching.")
                continue
            if "error" in message:
                raise RuntimeError(message["error"].get("message"))
            if kind != "tick":
                continue
            tick = message["tick"]
            epoch, price, pip = int(tick["epoch"]), tick["quote"], int(tick.get("pip_size", 2))
            if monitor.epochs and epoch > monitor.epochs[-1] + 2:
                req_id += 1
                lines, n = await fill_gap(ws, monitor, monitor.epochs[-1] + 1, epoch - 1, req_id, backlog)
                if n >= 5000:
                    raise LookupError("gap too long to fill in one request")
                say(f"(filled a gap of {n} tick(s); no trades on filled ticks)")
                for line in lines:
                    say(line)
                trader.active.clear()   # a batch whose 4s were missed is not traded
            stored_before = len(monitor.stored)
            lines = monitor.add_tick(epoch, price, pip)
            stored = len(monitor.stored)
            if stored > stored_before and stored % BATCH_SIZE == 0:
                done = stored // BATCH_SIZE - 1
                note = trader.close_batch(done, monitor.stored[done * BATCH_SIZE:stored])
                if note:
                    lines.append(f"     demo: batch {done}: {note}")
                    log.writerow({"kind": "batch", "utc": utc_now(), "batch_id": done, "note": note})
            batch_id = stored // BATCH_SIZE
            if monitor.digits[-1] == BARRIER_DIGIT and stored % BATCH_SIZE == 0 and epoch in monitor.pending:
                genome, decision = trader.open_batch(batch_id, monitor.pending[epoch], monitor.rows.get(epoch))
                lines.append(f"     demo: batch {batch_id} seat {genome}: {decision}"
                             + (f" ({trader.why})" if trader.why else "")
                             + (f", stake {trader.money():.2f} per trade" if decision == "GO" else ""))
                log.writerow({"kind": "seat", "utc": utc_now(), "batch_id": batch_id, "genome": genome,
                              "decision": decision, "stake": trader.money(), "note": trader.why})
            if monitor.digits[-1] == BARRIER_DIGIT and trader.should_buy(batch_id):
                req_id += 1
                stake = trader.money()
                await ws.send(json.dumps({"buy": 1, "price": stake, "subscribe": 1, "req_id": req_id,
                                          "parameters": {"amount": stake, "basis": "stake",
                                                         "contract_type": "DIGITMATCH", "barrier": "0",
                                                         "currency": currency, "duration": 1,
                                                         "duration_unit": "t",
                                                         "underlying_symbol": SYMBOL}}))
                genome = trader.active[batch_id][0]
                orders[req_id] = (batch_id, genome, stake, epoch)
                trader.bought(batch_id)
                log.writerow({"kind": "order", "utc": utc_now(), "batch_id": batch_id, "genome": genome,
                              "stake": stake, "tick_epoch": epoch,
                              "note": "DIGITMATCH 0, 1 tick, bought at a 4"})
            for line in lines:
                say(line)
            STATUS.show(tick_text(monitor, price, pip))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pick", required=True,
                        help="random: a random 'a 0' genome each batch; switch: change genome after a wrong call; "
                             "lead: the locked 0s rule; vote: net genome vote; lead+vote: both; "
                             "or a genome name such as W5 to use only that one")
    parser.add_argument("--min-vote", type=int, default=1,
                        help="vote picks: GO when (genomes GO 'a 0') - (genomes GO 'no 0') is at least this")
    parser.add_argument("--stake", type=float, default=0.40)
    parser.add_argument("--multiplier", type=float, default=1.125)
    parser.add_argument("--max-stake", type=float, default=5.00, help="stop trading if the stake would pass this")
    parser.add_argument("--stop-loss", type=float, default=20.00, help="stop trading at this session loss")
    parser.add_argument("--minutes", type=float, help="stop after this many minutes")
    parser.add_argument("--seed", type=int, help="seed for the genome choice")
    parser.add_argument("--watchlist", default=str(WATCHLIST_JSON))
    args = parser.parse_args()
    load_env()
    token = os.environ.get("DERIV_DEMO_TOKEN")
    if not token:
        raise SystemExit("Put DERIV_DEMO_TOKEN=<your demo account API token> in .env (or the environment) first.")
    app_id = os.environ.get("DERIV_APP_ID")
    with open(args.watchlist, encoding="utf-8") as f:
        rules = json.load(f)["rules"]
    try:
        args.pick = normalize_pick(args.pick, rules)
    except ValueError as err:
        raise SystemExit(str(err))
    lead = json.loads(LEAD_JSON.read_text(encoding="utf-8")) if args.pick in ("lead", "lead+vote") else None
    trader = Trader(rules, args.pick, args.stake, args.multiplier, args.max_stake, args.stop_loss,
                    rng=random.Random(args.seed), lead=lead, min_vote=args.min_vote)
    _, currency, balance = demo_socket_url(token, app_id)   # checks the demo account before anything else
    say(f"DEMO account, {currency}, balance {balance}. Pick: {args.pick}. Stake {args.stake:.2f}, "
          f"x{args.multiplier} after a batch with all trades lost.")
    if args.pick in RULE_PICKS:
        if lead:
            say(f"0s rule: GO when {lead['feature']} >= {lead['threshold']} ({lead['claim']})")
        if args.pick != "lead":
            say(f"Vote: GO when the net vote for 'a 0' is {args.min_vote:+d} or more. Voters:")
            for rule in rules:
                say(f"  {rule['name']} ({rule['bet']}): {describe(rule)}")
    else:
        say("Genomes that can hold the seat:")
        for rule in rules:
            if rule["name"] in trader.seats:
                say(f"  {rule['name']}: {describe(rule)}")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DEMO_DIR / f"demo_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    say(f"Demo log: {log_path}\n")
    stop_at = time.time() + args.minutes * 60 if args.minutes else float("inf")
    with open(log_path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DEMO_FIELDS)
        writer.writeheader()

        class Flushing:
            def writerow(self, row):
                writer.writerow(row)
                f.flush()

        log, monitor = Flushing(), None
        try:
            while time.time() < stop_at:
                if monitor is None:
                    monitor = LiveMonitor(load_history(), rules, None)
                    trader.active.clear()
                try:
                    asyncio.run(run(monitor, trader, log, currency, token, app_id, stop_at))
                except (OSError, ConnectionError, RuntimeError, ConnectionClosed) as err:
                    if time.time() >= stop_at:
                        break
                    say(f"Connection problem ({err}); reconnecting in 5 seconds.")
                    trader.active.clear()
                    time.sleep(5)
                except LookupError as err:
                    say(f"Restarting from saved history ({err}).")
                    save_snapshot(monitor)
                    monitor = None
                    time.sleep(5)
        except KeyboardInterrupt:
            say("\nStopping.")
        finally:
            if monitor is not None:
                save_snapshot(monitor)
    for line in trader.streak_report():
        say(line)
    say(f"Session settled profit: {trader.profit:+.2f} {currency} (demo). Log: {log_path}")


if __name__ == "__main__":
    main()
