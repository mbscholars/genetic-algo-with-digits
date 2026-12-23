"""Demo trader: the live monitor's calls placed as DIGITMATCH 0 trades on a Deriv DEMO account.

Virtual money only. The script lists your Deriv accounts, uses the one whose account_type is
"demo", and stops if Deriv does not hand back a demo WebSocket. There is no switch for a real account.

    Put DERIV_DEMO_TOKEN=... and DERIV_APP_ID=... in the project's .env file (kept out of git),
    or set them in the environment; the token is never typed as an argument.
    python -m ga_digits.demo_trade --pick random
    python -m ga_digits.demo_trade --pick switch --minutes 60
    python -m ga_digits.demo_trade --pick W5       # one genome only (W5, w5 or 5 all work)
    python -m ga_digits.demo_trade --pick lead+vote --min-vote 1
    python -m ga_digits.demo_trade --pick traderB  # evolved trader B3 at $1 (see below)
    python -m ga_digits.demo_trade --pick over5    # one DIGITOVER 5 at $1 right now, to see the payout
    python -m ga_digits.demo_trade --pick under4 --count 3 --stake 2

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

--pick traderB runs a frozen evolved trader from data/trader_b.json instead (--genome B3 by
default, which starts at $1; --start-stake 0.5|1|2|5|10 changes the starting level). It works in
sessions of 100 chances, one chance at each 4. At each 4 it picks a contract (even/odd, over/under,
matches, differs) from its own results so far in the session, buys it for 1 tick at its current
stake, and moves the stake after a win or a loss as its genome says. It stops trading for the
rest of the session at its take-profit or stop-loss, then starts a new session after the 100th
chance. Decisions use the digit after the 4 (Deriv settled every earlier demo contract on that
tick); money uses Deriv's own settlement, and any disagreement is printed and logged. Paper
check before freezing: on random digits every trader B genome loses money on average.

--pick over5 / --pick under4 is a quick check with no conditions: it buys --count (1) one-tick
DIGITOVER 5 or DIGITUNDER 4 contracts straight away, one after another, at --stake ($1 here),
and prints what Deriv charged, what it pays, the payout as a multiple of the stake, the win rate
that payout needs to break even, the exit digit and the result.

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
from .digits import format_quote, last_digit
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
TRADER_B_JSON = DATA_DIR / "trader_b.json"

# Evolved trader B: the genome's indices point into these lists (exactly as when it was bred).
B_STAKES = [0.5, 1, 2, 5, 10]
B_CONTRACTS = ([("DIGITEVEN", None), ("DIGITODD", None)] + [("DIGITOVER", str(b)) for b in range(9)]
               + [("DIGITUNDER", str(b)) for b in range(1, 10)] + [("DIGITMATCH", str(d)) for d in range(10)]
               + [("DIGITDIFF", str(d)) for d in range(10)])
B_INPUTS = ["last trade won", "win run", "loss run", "wins in last 10", "session profit $", "trades so far"]
B_THRESHOLDS = [[0, 1], list(range(9)), list(range(9)), list(range(11)), [-50, -20, -10, -5, -2, 0, 2, 5, 10, 20],
                list(range(10, 100, 10))]
B_TAKE_PROFIT = [None, 1, 2, 5, 10, 20]
B_STOP_LOSS = [None, 10, 25, 50, 100]
B_SESSION = 100     # chances (4s) per session


def b_wins(contract: int, digit: int) -> bool:
    kind, barrier = B_CONTRACTS[contract]
    b = None if barrier is None else int(barrier)
    return {"DIGITEVEN": digit % 2 == 0, "DIGITODD": digit % 2 == 1, "DIGITOVER": b is not None and digit > b,
            "DIGITUNDER": b is not None and digit < b, "DIGITMATCH": digit == b, "DIGITDIFF": digit != b}[kind]


def b_contract_text(contract: int) -> str:
    kind, barrier = B_CONTRACTS[contract]
    return kind[5:].lower() + ("" if barrier is None else " " + barrier)


def load_trader_b(name: str, path=TRADER_B_JSON):
    """The frozen genome called name (B3, b3 and 3 all mean B3)."""
    doc = json.loads(open(path, encoding="utf-8").read())
    want = "B" + name.strip().upper().removeprefix("B")
    for entry in doc["genomes"]:
        if entry["name"] == want:
            return entry
    raise ValueError(f"--genome {name}: use one of {', '.join(e['name'] for e in doc['genomes'])}")


class SessionTrader:
    """Evolved trader B, one decision at a time. No network here.

    decide() at each 4 returns (contract index, stake) or None; settle(digit, payout) with the
    digit after that 4. Mirrors the paper version exactly: same inputs, same order of checks."""

    def __init__(self, genome: dict, start_level: int | None = None, run_stop_loss: float = 100.0,
                 session_len: int = B_SESSION):
        self.g = genome
        self.base = genome["base"] if start_level is None else start_level
        self.rules = [r for r in genome["rules"] if r[0]]
        self.tp, self.sl = B_TAKE_PROFIT[genome["tp"]], B_STOP_LOSS[genome["sl"]]
        self.session_len, self.run_stop_loss = session_len, run_stop_loss
        self.session = 0
        self.results = []                # (session number, profit, trades, how it ended)
        self.run_profit = 0.0            # local, from the digits
        self.deriv_profit = 0.0          # from Deriv's settlements
        self.stopped = None
        self.pending = None              # (contract, stake, payout) bought at the last 4
        self.new_session()

    def new_session(self):
        self.session += 1
        self.chances, self.level, self.profit, self.history = 0, self.base, 0.0, []
        self.win_run = self.loss_run = self.trades = 0
        self.ended = None

    def close_session(self, reason: str) -> str:
        self.results.append((self.session, self.profit, self.trades, self.ended or reason))
        line = (f"session {self.session} over: {self.trades} trade(s), profit {self.profit:+.2f} "
                f"({self.ended or reason})")
        self.new_session()
        return line

    def inputs(self):
        return (self.history[-1] if self.history else 0, self.win_run, self.loss_run, sum(self.history[-10:]),
                self.profit, self.trades)

    def choose(self) -> int:
        f = self.inputs()
        for _, which, op, t, contract in self.rules:
            limit = B_THRESHOLDS[which][t % len(B_THRESHOLDS[which])]
            if (f[which] <= limit) if op == 0 else (f[which] >= limit):
                return contract
        return self.g["default"]

    def decide(self):
        """A 4 arrived. Returns ((contract, stake) or None, [lines])."""
        lines = []
        if self.chances >= self.session_len:
            lines.append(self.close_session("100 chances used"))
        self.chances += 1
        if self.stopped or self.ended:
            return None, lines
        if self.tp is not None and self.profit >= self.tp:
            self.ended = f"take-profit {self.tp} reached"
        elif self.sl is not None and self.profit <= -self.sl:
            self.ended = f"stop-loss {self.sl} reached"
        if self.ended:
            lines.append(f"session {self.session}: {self.ended}; no more trades until chance {self.session_len}")
            return None, lines
        contract = self.choose()
        self.pending = (contract, B_STAKES[self.level], None)
        return (contract, B_STAKES[self.level]), lines

    def filled(self, payout: float):
        contract, stake, _ = self.pending
        self.pending = (contract, stake, payout)

    def cancel(self):
        self.pending = None

    def settle(self, digit: int):
        """The digit after the 4 the pending trade was bought at. Returns (won, profit)."""
        contract, stake, payout = self.pending
        self.pending = None
        self.trades += 1
        won = b_wins(contract, digit)
        g = self.g
        if won:
            profit = payout - stake
            self.history.append(1); self.win_run += 1; self.loss_run = 0
            m = g["win"]
            self.level = (self.level if m == 0 else self.base if m == 1 else min(self.level + 1, 4) if m == 2
                          else max(self.level - 1, 0))
        else:
            profit = -stake
            self.history.append(0); self.loss_run += 1; self.win_run = 0
            m = g["loss"]
            self.level = (self.level if m == 0 else self.base if m == 1 else min(self.level + 1, 4) if m == 2
                          else min(self.level + 2, 4))
        self.profit += profit
        self.run_profit += profit
        if self.run_profit <= -self.run_stop_loss and not self.stopped:
            self.stopped = f"loss {-self.run_profit:.2f} reached --stop-loss {self.run_stop_loss:.2f}"
        return won, profit

    def gap(self) -> list[str]:
        """Ticks went missing: the pending trade's digit is unknown, so the session is closed."""
        self.pending = None
        return [self.close_session("ticks missing; session closed")]

    def report(self) -> list[str]:
        done = self.results + ([(self.session, self.profit, self.trades, self.ended or "still open")]
                               if self.trades else [])
        if not done:
            return ["No trade was made."]
        wins = sum(p > 0 for _, p, _, _ in done)
        lines = [f"Sessions: {len(done)}, in profit: {wins}, total {sum(p for _, p, _, _ in done):+.2f} "
                 f"from the digits; Deriv's settlements total {self.deriv_profit:+.2f}"]
        for n, p, t, why in done:
            lines.append(f"  session {n}: {t} trade(s), {p:+.2f} ({why})")
        return lines
DEMO_FIELDS = ["kind", "utc", "batch_id", "genome", "decision", "stake", "tick_epoch", "contract_id",
               "buy_price", "payout", "status", "profit", "exit_spot_time", "note"]


QUICK = {"over5": ("DIGITOVER", "5", "Over 5"), "under4": ("DIGITUNDER", "4", "Under 4")}


async def run_quick(pick, stake, count, currency, token, app_id, log):
    """Buy `count` one-tick contracts of one kind straight away; return [(buy_price, payout, profit)]."""
    import websockets
    from .live import ask
    contract_type, barrier, text = QUICK[pick]
    url, _, _ = demo_socket_url(token, app_id)
    params = {"amount": stake, "basis": "stake", "contract_type": contract_type, "barrier": barrier,
              "currency": currency, "duration": 1, "duration_unit": "t", "underlying_symbol": SYMBOL}
    results = []
    async with websockets.connect(url, ping_interval=20, max_size=2 ** 24) as ws:
        backlog = []
        for n in range(1, count + 1):
            log.writerow({"kind": "order", "utc": utc_now(), "batch_id": n, "decision": text, "stake": stake})
            reply = await ask(ws, {"buy": 1, "price": stake, "subscribe": 1, "parameters": params}, n, backlog)
            buy = reply["buy"]
            cost, payout = float(buy["buy_price"]), float(buy["payout"])
            log.writerow({"kind": "filled", "utc": utc_now(), "batch_id": n, "decision": text, "stake": stake,
                          "contract_id": buy["contract_id"], "buy_price": cost, "payout": payout})
            say(f"Trade {n}: bought {text} for {cost:.2f} {currency}; pays {payout:.2f} if it wins "
                f"= {payout / cost:.3f}x the stake (break-even {cost / payout:.2%} wins)")
            while True:
                message = backlog.pop(0) if backlog else json.loads(await asyncio.wait_for(ws.recv(), 30))
                if "error" in message:
                    raise RuntimeError(message["error"].get("message"))
                poc = message.get("proposal_open_contract") or {}
                if poc.get("contract_id") == buy["contract_id"] and poc.get("is_sold"):
                    break
            profit = float(poc.get("profit", 0))
            exit_tick = poc.get("exit_spot", poc.get("exit_tick"))   # Deriv's options API calls it exit_spot
            digit = last_digit(float(exit_tick), int(poc.get("pip_size", 2))) if exit_tick is not None else "?"
            log.writerow({"kind": "settled", "utc": utc_now(), "batch_id": n, "decision": text, "stake": stake,
                          "contract_id": buy["contract_id"], "buy_price": cost, "payout": payout,
                          "status": poc.get("status"), "profit": profit, "exit_spot_time": poc.get("exit_spot_time", poc.get("exit_tick_time")),
                          "note": f"exit digit {digit}"})
            say(f"         exit digit {digit}: {'WON' if profit > 0 else 'lost'} {profit:+.2f} {currency}")
            results.append((cost, payout, profit))
    return results


def main_quick(args, token, app_id) -> None:
    pick = args.pick.strip().lower()
    stake = 1.0 if args.stake is None else args.stake
    _, currency, balance = demo_socket_url(token, app_id)   # checks the demo account before anything else
    say(f"DEMO account, {currency}, balance {balance}. Quick check: {args.count} x {QUICK[pick][2]}, "
        f"1 tick, stake {stake:.2f}, no conditions.")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DEMO_DIR / f"demo_{pick}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    with open(log_path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DEMO_FIELDS)
        writer.writeheader()
        results = asyncio.run(run_quick(pick, stake, args.count, currency, token, app_id, writer))
    cost = sum(r[0] for r in results)
    payout = sum(r[1] for r in results)
    wins = sum(r[2] > 0 for r in results)
    say(f"\n{len(results)} trade(s), {wins} won, profit {sum(r[2] for r in results):+.2f} {currency} (demo). "
        f"Payout {payout / cost:.3f}x the stake, so break-even is {cost / payout:.2%} wins. Log: {log_path}")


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


async def run_b(sess, entry, log, currency, token, app_id, stop_at):
    """Evolved trader B on the demo account: one decision at each 4, settled on the next tick."""
    import websockets
    from .live import ask
    url, _, _ = demo_socket_url(token, app_id)
    req_id, contracts, last_epoch = 1, {}, None
    name = entry["name"]

    def compare(cid):
        """Once both the digit and Deriv have settled a contract, flag any disagreement."""
        c = contracts[cid]
        if c["local"] is None or c["deriv"] is None:
            return
        contracts.pop(cid)
        if (c["deriv"] > 0) != c["local"]:
            say(f"     NOTE: Deriv settled contract {cid} {'won' if c['deriv'] > 0 else 'lost'}, "
                f"but the digit after the 4 said {'won' if c['local'] else 'lost'}")
            log.writerow({"kind": "mismatch", "utc": utc_now(), "batch_id": c["session"], "genome": name,
                          "contract_id": cid, "profit": c["deriv"],
                          "note": "Deriv's result differs from the digit after the 4"})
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
            if kind == "proposal_open_contract":
                poc = message.get("proposal_open_contract") or {}
                if "error" in message or not poc.get("is_sold") or poc.get("contract_id") not in contracts:
                    continue
                c = contracts[poc["contract_id"]]
                if c["deriv"] is not None:
                    continue
                c["deriv"] = profit = float(poc.get("profit", 0))
                sess.deriv_profit += profit
                log.writerow({"kind": "settled", "utc": utc_now(), "batch_id": c["session"], "genome": name,
                              "decision": b_contract_text(c["contract"]), "stake": c["stake"],
                              "tick_epoch": c["epoch"], "contract_id": poc["contract_id"],
                              "buy_price": poc.get("buy_price"), "payout": poc.get("payout"),
                              "status": poc.get("status"), "profit": profit,
                              "exit_spot_time": poc.get("exit_spot_time")})
                compare(poc["contract_id"])
                continue
            if "error" in message:
                raise RuntimeError(message["error"].get("message"))
            if kind != "tick":
                continue
            tick = message["tick"]
            epoch, price, pip = int(tick["epoch"]), tick["quote"], int(tick.get("pip_size", 2))
            if last_epoch is not None and epoch <= last_epoch:
                continue
            digit = last_digit(price, pip)
            lines = []
            if last_epoch is not None and epoch > last_epoch + 2 and sess.pending:
                lines += sess.gap()
                log.writerow({"kind": "gap", "utc": utc_now(), "batch_id": sess.session, "tick_epoch": epoch,
                              "note": f"ticks missing after {last_epoch}; session closed"})
            if sess.pending:
                contract, stake, _ = sess.pending
                won, profit = sess.settle(digit)
                for cid in [k for k, c in contracts.items() if c["epoch"] == last_epoch and c["local"] is None]:
                    contracts[cid]["local"] = won
                    compare(cid)
                lines.append(f"     {b_contract_text(contract)} at {stake:.2f}: digit {digit}, "
                             f"{'WON' if won else 'lost'} {profit:+.2f} | session {sess.session} "
                             f"{sess.profit:+.2f}, run {sess.run_profit:+.2f}")
                if sess.stopped:
                    lines.append(f"TRADING STOPPED: {sess.stopped}. Still watching.")
            if digit == BARRIER_DIGIT:
                order, more = sess.decide()
                lines += more
                for line in more:
                    log.writerow({"kind": "session", "utc": utc_now(), "batch_id": sess.session, "genome": name,
                                  "note": line})
                if order:
                    contract, stake = order
                    kind_, barrier = B_CONTRACTS[contract]
                    params = {"amount": stake, "basis": "stake", "contract_type": kind_, "currency": currency,
                              "duration": 1, "duration_unit": "t", "underlying_symbol": SYMBOL}
                    if barrier is not None:
                        params["barrier"] = barrier
                    req_id += 1
                    log.writerow({"kind": "order", "utc": utc_now(), "batch_id": sess.session, "genome": name,
                                  "decision": b_contract_text(contract), "stake": stake, "tick_epoch": epoch,
                                  "note": f"chance {sess.chances} of {sess.session_len}"})
                    try:
                        reply = await ask(ws, {"buy": 1, "price": stake, "subscribe": 1, "parameters": params},
                                          req_id, backlog)
                    except RuntimeError as err:
                        sess.cancel()
                        log.writerow({"kind": "rejected", "utc": utc_now(), "batch_id": sess.session,
                                      "genome": name, "stake": stake, "tick_epoch": epoch, "note": str(err)})
                        lines.append(f"     buy rejected: {err}")
                    else:
                        buy = reply["buy"]
                        sess.filled(float(buy["payout"]))
                        contracts[buy["contract_id"]] = {"session": sess.session, "contract": contract,
                                                         "stake": stake, "epoch": epoch, "local": None,
                                                         "deriv": None}
                        log.writerow({"kind": "filled", "utc": utc_now(), "batch_id": sess.session,
                                      "genome": name, "decision": b_contract_text(contract), "stake": stake,
                                      "tick_epoch": epoch, "contract_id": buy["contract_id"],
                                      "buy_price": buy.get("buy_price"), "payout": buy.get("payout")})
                        lines.append(f"{datetime.fromtimestamp(epoch, timezone.utc):%H:%M:%S}  4 -> session "
                                     f"{sess.session}, chance {sess.chances}: buy {b_contract_text(contract)} "
                                     f"at {stake:.2f} (pays {float(buy['payout']):.2f})")
            last_epoch = epoch
            for line in lines:
                say(line)
            STATUS.show(f"tick {format_quote(price, pip)}  digit {digit} | session {sess.session}, chance "
                        f"{sess.chances}/{sess.session_len}, session {sess.profit:+.2f}, run {sess.run_profit:+.2f}")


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
                             "traderB: the frozen evolved trader (see --genome); "
                             "over5 / under4: take --count trades straight away to see the payout; "
                             "or a genome name such as W5 to use only that one")
    parser.add_argument("--min-vote", type=int, default=1,
                        help="vote picks: GO when (genomes GO 'a 0') - (genomes GO 'no 0') is at least this")
    parser.add_argument("--genome", default="B3", help="traderB: which frozen genome (B0 to B7; default B3, $1)")
    parser.add_argument("--start-stake", type=float, help="traderB: starting stake, one of 0.5, 1, 2, 5, 10")
    parser.add_argument("--stake", type=float, help="stake per trade (default 0.40; over5/under4 1.00)")
    parser.add_argument("--count", type=int, default=1, help="over5/under4: how many trades to take")
    parser.add_argument("--multiplier", type=float, default=1.125)
    parser.add_argument("--max-stake", type=float, default=5.00, help="stop trading if the stake would pass this")
    parser.add_argument("--stop-loss", type=float, help="stop trading at this loss for the whole run "
                                                        "(default 20.00; traderB 100.00)")
    parser.add_argument("--minutes", type=float, help="stop after this many minutes")
    parser.add_argument("--seed", type=int, help="seed for the genome choice")
    parser.add_argument("--watchlist", default=str(WATCHLIST_JSON))
    args = parser.parse_args()
    load_env()
    token = os.environ.get("DERIV_DEMO_TOKEN")
    if not token:
        raise SystemExit("Put DERIV_DEMO_TOKEN=<your demo account API token> in .env (or the environment) first.")
    app_id = os.environ.get("DERIV_APP_ID")
    if args.pick.strip().lower() == "traderb":
        return main_trader_b(args, token, app_id)
    if args.pick.strip().lower() in QUICK:
        return main_quick(args, token, app_id)
    if args.stake is None:
        args.stake = 0.40
    if args.stop_loss is None:
        args.stop_loss = 20.00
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


def main_trader_b(args, token, app_id) -> None:
    try:
        entry = load_trader_b(args.genome)
    except ValueError as err:
        raise SystemExit(str(err))
    level = None
    if args.start_stake is not None:
        if args.start_stake not in B_STAKES:
            raise SystemExit(f"--start-stake must be one of {', '.join(map(str, B_STAKES))}")
        level = B_STAKES.index(args.start_stake)
    run_stop = 100.0 if args.stop_loss is None else args.stop_loss
    sess = SessionTrader(entry["genome"], level, run_stop)
    _, currency, balance = demo_socket_url(token, app_id)   # checks the demo account before anything else
    say(f"DEMO account, {currency}, balance {balance}. Evolved trader {entry['name']}: {entry['in_words']}")
    say(f"Starting stake {B_STAKES[sess.base]:.2f}. Sessions of {B_SESSION} chances (one at each 4). "
        f"Stops trading at a run loss of {run_stop:.2f}.")
    say("Paper warning: on random digits this genome loses money on average; most sessions win a little, "
        "a few lose a lot.")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DEMO_DIR / f"demo_{entry['name']}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    say(f"Demo log: {log_path}\n")
    stop_at = time.time() + args.minutes * 60 if args.minutes else float("inf")
    with open(log_path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DEMO_FIELDS)
        writer.writeheader()

        class Flushing:
            def writerow(self, row):
                writer.writerow(row)
                f.flush()

        try:
            while time.time() < stop_at:
                try:
                    asyncio.run(run_b(sess, entry, Flushing(), currency, token, app_id, stop_at))
                except (OSError, ConnectionError, RuntimeError, ConnectionClosed) as err:
                    if time.time() >= stop_at:
                        break
                    say(f"Connection problem ({err}); closing the session and reconnecting in 5 seconds.")
                    if sess.pending or sess.trades:
                        say(sess.gap()[0])
                    time.sleep(5)
        except KeyboardInterrupt:
            say("\nStopping.")
    STATUS.clear()
    for line in sess.report():
        say(line)
    say(f"Log: {log_path}")


if __name__ == "__main__":
    main()
