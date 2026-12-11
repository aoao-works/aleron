import re

AMOUNT = re.compile(r'[0-9]+')


def main():
    try:
        with open('commands.txt', encoding='utf-8') as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        print('error: cannot read commands.txt')
        return

    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    balances = {}
    failed = 0

    def parse_amount(token):
        if token is None or AMOUNT.fullmatch(token) is None:
            return None
        value = int(token)
        if value <= 0:
            return None
        return value

    for number, raw in enumerate(lines, start=1):
        parts = raw.split()
        if not parts:
            continue
        word = parts[0]
        args = parts[1:]

        def fail(reason):
            nonlocal failed
            failed += 1
            print(f'line {number}: {reason}')

        if word == 'deposit' and len(args) == 2:
            name, token = args
            amount = parse_amount(token)
            if amount is None:
                fail(f'bad amount {token}')
                continue
            balances[name] = balances.get(name, 0) + amount

        elif word == 'withdraw' and len(args) == 2:
            name, token = args
            amount = parse_amount(token)
            if amount is None:
                fail(f'bad amount {token}')
                continue
            if name not in balances:
                fail(f'no account {name}')
                continue
            if amount > balances[name]:
                fail(f'{name} has only {balances[name]}')
                continue
            balances[name] -= amount

        elif word == 'transfer' and len(args) == 3:
            source, target, token = args
            amount = parse_amount(token)
            if amount is None:
                fail(f'bad amount {token}')
                continue
            if source not in balances:
                fail(f'no account {source}')
                continue
            if amount > balances[source]:
                fail(f'{source} has only {balances[source]}')
                continue
            balances[source] -= amount
            balances[target] = balances.get(target, 0) + amount

        elif word == 'close' and len(args) == 1:
            name = args[0]
            if name not in balances:
                fail(f'no account {name}')
                continue
            if balances[name] != 0:
                fail(f'{name} is not empty')
                continue
            del balances[name]

        elif word in ('deposit', 'withdraw', 'transfer', 'close'):
            # Right command word, wrong number of fields: the amount check
            # comes first, so report it when the last field is not a valid amount.
            token = args[-1] if args else None
            if word == 'close':
                fail(f'no account {" ".join(args)}'.rstrip())
            elif parse_amount(token) is None:
                fail(f'bad amount {token if token is not None else ""}'.rstrip())
            else:
                fail(f'unknown command {word}')

        else:
            fail(f'unknown command {word}')

    for name in sorted(balances):
        print(f'{name} {balances[name]}')
    print(f'total {sum(balances.values())} failed {failed}')


main()
