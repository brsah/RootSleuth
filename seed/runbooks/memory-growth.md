# Memory keeps growing
Services: ad, cart, checkout, currency, email, frontend, payment, product-catalog, quote, recommendation, shipping, accounting, fraud-detection

## Symptoms
Memory climbs steadily for a long time while traffic stays flat. Latency rises late, as garbage collection takes longer. The container may restart with an out-of-memory error, after which memory drops and starts climbing again.

## Checks
Look at memory over the longest period available. A sudden step points to a cache or a large request, not a leak. Compare memory with the request rate to rule out growth from traffic.

## Safe next steps
Suggest a controlled restart to win time, and a heap profile before the restart so the leak can be found.
