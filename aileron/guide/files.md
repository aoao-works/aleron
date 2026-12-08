# Programs in several files (`use`)

`use "lib/data.ail"` (top level, relative path) makes that file's items visible; one namespace (names unique across files), each file read once, a used file's `main` ignored. Errors name the file; `aileron sig main.ail` lists all interfaces.
