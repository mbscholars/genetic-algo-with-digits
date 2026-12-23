"""Turn a Deriv price into the last digit a trader actually sees.

The API sends prices as JSON numbers, so a quote displayed as 1234.50 arrives as 1234.5:
the trailing 0 disappears and 0 seems never to be the last digit. Padding every price back
to the symbol's pip size (its number of decimal places) restores the missing 0s.
"""
from decimal import Decimal, ROUND_HALF_EVEN


def format_quote(price, pip_size: int) -> str:
    """Return the quote as Deriv displays it, with exactly `pip_size` decimal places."""
    quantum = Decimal(1).scaleb(-pip_size)  # pip_size 2 -> Decimal("0.01")
    return str(Decimal(str(price)).quantize(quantum, rounding=ROUND_HALF_EVEN))


def last_digit(price, pip_size: int) -> int:
    """Return the final displayed digit of a quote, including trailing 0s."""
    return int(format_quote(price, pip_size)[-1])
