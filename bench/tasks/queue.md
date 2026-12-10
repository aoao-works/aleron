# Task: queue — three workers

File (in the working directory; a copy is in `bench/data/queue/`): `jobs.txt`, one job per line: `<arrival> <duration> <name>`
(whole minutes), in no particular order.

Three workers, 1 to 3, take the jobs in order of arrival (jobs that arrive at the same time: by name). Each job goes to the
worker who is free earliest (ties: the lowest number) and starts when both the job has arrived and the worker is free. A job
that would have to wait more than 10 minutes is dropped instead: nobody does it.

Print one line per job in the order they are taken: `<name> worker <w> <start>-<end>` or `<name> dropped after <minutes it
would have waited>`. Then for each worker `worker <w>: <jobs done> jobs, busy <minutes>`, then
`average wait <average over the jobs that were done, two decimals>`, then `longest wait <minutes> (<name>)` (ties: the first taken).

Pass: the output is exactly right.
