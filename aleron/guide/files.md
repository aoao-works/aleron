# Programs in several files (`use`)

`use "lib/data.ale"` (top level, relative path) makes that file's items visible; one namespace (names unique across files), each file read once, a used file's `main` ignored. Errors name the file; `aleron sig main.ale` lists all interfaces.
