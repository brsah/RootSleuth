# Connection pool used up
Services: accounting, cart, checkout, frontend, product-catalog, recommendation

## Symptoms
Requests wait for a free connection. Logs mention a pool timeout, too many clients, or no available connections. The number of open connections reaches a ceiling and stays flat. Latency rises before errors do.

## Checks
Compare open connections with the configured limit. Look for connections that are held for a long time, or a rise in traffic that explains the demand.

## Safe next steps
Suggest raising the pool limit only if the database has room. Otherwise find the code that does not release its connections.
