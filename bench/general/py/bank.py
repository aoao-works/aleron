class BankError(Exception):
    pass


class Bank:
    def __init__(self):
        self.accounts = {}

    def deposit(self, name, amount):
        if amount <= 0:
            raise BankError("amount must be positive")
        self.accounts[name] = self.accounts.get(name, 0) + amount

    def withdraw(self, name, amount):
        if name not in self.accounts:
            raise BankError(f"no account {name}")
        if self.accounts[name] < amount:
            raise BankError(f"{name} has only {self.accounts[name]}")
        self.accounts[name] -= amount

    def transfer(self, a, b, amount):
        self.withdraw(a, amount)
        self.deposit(b, amount)


bank = Bank()
bank.deposit("ann", 100)
bank.deposit("bob", 50)
for a, b, amount in [("ann", "bob", 30), ("bob", "cy", 200), ("dan", "ann", 5), ("ann", "bob", 70)]:
    try:
        bank.transfer(a, b, amount)
        print(f"{a}->{b} {amount} ok")
    except BankError as e:
        print(f"{a}->{b} {amount} failed: {e}")
for name, amount in sorted(bank.accounts.items()):
    print(f"{name}={amount}")
