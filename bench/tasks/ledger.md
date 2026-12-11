# Task: ledger — run bank commands from a file

File (in the working directory; a copy is in `bench/data/ledger/`): `commands.txt`, one command per line:
`deposit <name> <amount>`, `withdraw <name> <amount>`, `transfer <from> <to> <amount>`, `close <name>`.

Rules:
- Amounts are whole numbers. An account exists from its first successful deposit (or transfer into it) until it is closed.
- If a command fails, it changes nothing, and the program prints `line <n>: <reason>` (n counts from 1) and goes on.
  Check in this order; the first that applies is the reason:
  1. `unknown command <word>`: the first word is not one of the four
  2. `bad amount <text>`: the amount is not a whole number, or is not positive
  3. `no account <name>`: withdraw, close, or the source of a transfer names an account that does not exist
  4. `<name> has only <balance>`: withdraw or transfer of more than the account holds
  5. `<name> is not empty`: close of an account whose balance is not 0
- If the file cannot be read, print one line starting with `error:` and stop.

At the end print one line per open account in alphabetical order, `<name> <balance>`, then `total <sum> failed <number of failed commands>`.

Pass: the output is exactly right.
