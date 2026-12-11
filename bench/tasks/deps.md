# Task: deps — build order of modules

File (in the working directory; a copy is in `bench/data/deps/`): `deps.txt`. Each line is `<module>: <module> <module> ...`:
the module on the left needs the ones on the right (there may be none). Every module has a line of its own.

Work out a build order in which every module comes after everything it needs. Whenever several modules can be built next,
take the alphabetically first. Modules that can never be built (they are in a cycle, or need a module that is) are left out.

Print:
1. `order: <modules in build order, separated by spaces>`
2. `stuck: <modules that can never be built, alphabetical, separated by spaces>`
3. `depth: <n>`: the number of modules on the longest chain of needs among the modules that can be built
   (a module that needs nothing is a chain of 1)

Pass: the output is exactly right.
