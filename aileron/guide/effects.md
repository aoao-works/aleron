# Effects (io, fs, train, net) and `uses` contracts

`io` print, `fs` files, `train` step, `net("host")` HTTP to that host. Inferred from the body and propagated to callers (`aileron sig` lists them); nothing to write. `uses {io, train}` written after the parameters is a contract (`uses {}`: pure): using more is an error, unused is a warning. `http_get` with a computed URL needs `uses {net("host")}`. Random functions are pure (`seed=` required).
