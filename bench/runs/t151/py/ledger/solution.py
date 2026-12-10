import re

WHOLE_NUMBER = re.compile(r'[0-9]+')


def parse_amount(text):
    if WHOLE_NUMBER.fullmatch(text) and int(text) > 0:
        return int(text)
    return None


def run(words, balances):
    """Run one command. Return None on success or the failure reason."""
    command = words[0]

    if command == 'deposit':
        name, text = words[1], words[2]
        amount = parse_amount(text)
        if amount is None:
            return f'bad amount {text}'
        balances[name] = balances.get(name, 0) + amount
        return None

    if command == 'withdraw':
        name, text = words[1], words[2]
        amount = parse_amount(text)
        if amount is None:
            return f'bad amount {text}'
        if name not in balances:
            return f'no account {name}'
        if amount > balances[name]:
            return f'{name} has only {balances[name]}'
        balances[name] -= amount
        return None

    if command == 'transfer':
        source, target, text = words[1], words[2], words[3]
        amount = parse_amount(text)
        if amount is None:
            return f'bad amount {text}'
        if source not in balances:
            return f'no account {source}'
        if amount > balances[source]:
            return f'{source} has only {balances[source]}'
        balances[source] -= amount
        balances[target] = balances.get(target, 0) + amount
        return None

    if command == 'close':
        name = words[1]
        if name not in balances:
            return f'no account {name}'
        if balances[name] != 0:
            return f'{name} is not empty'
        del balances[name]
        return None

    return f'unknown command {command}'


def main():
    try:
        with open('commands.txt', encoding='utf-8') as f:
            lines = f.read().splitlines()
    except OSError as err:
        print(f'error: cannot read commands.txt ({err.strerror})')
        return

    balances = {}
    failed = 0
    for number, line in enumerate(lines, start=1):
        words = line.split()
        if words:
            reason = run(words, balances)
        else:
            reason = 'unknown command '
        if reason is not None:
            failed += 1
            print(f'line {number}: {reason}')

    for name in sorted(balances):
        print(f'{name} {balances[name]}')
    total = sum(balances.values())
    print(f'total {total} failed {failed}')


main()
