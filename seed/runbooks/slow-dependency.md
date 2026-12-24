# Callers time out waiting for a service
Services: ad, cart, checkout, currency, email, frontend, payment, product-catalog, quote, recommendation, shipping, accounting, fraud-detection

## Symptoms
Several services report deadline exceeded or timeout errors that name the same downstream service. That service has high latency, while its own error rate may stay low.

## Checks
Follow the slowest trace to its deepest slow operation. That service is the source, and the callers above it are victims. Check whether it waits on a database, or whether its connections are used up, which is a different fault.

## Safe next steps
Suggest that the owning team checks the slow service first. Shorter timeouts or a circuit breaker in the callers limit the damage.
