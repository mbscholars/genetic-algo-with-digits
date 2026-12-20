# GA digit prediction

Research project: can an evolutionary algorithm predict whether digit 0 appears in the next
15-digit batch of the Deriv Volatility 100 (R_100) tick stream, using only digits that follow a 4?

Each stage of the work lives on its own branch:

| Stage | Branch | What it does |
| --- | --- | --- |
| 1 | `stage-1-data-input` | Fetches R_100 tick history, extracts the true last digit, builds Dataset 1 |

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
```
