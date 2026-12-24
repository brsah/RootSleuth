# Orders are delayed in the queue
Services: accounting, checkout, fraud-detection

## Symptoms
Checkout works, but orders appear late in accounting or fraud checks. The queue grows because consumers read more slowly than checkout writes.

## Checks
Check the consumers' memory, connections and errors before blaming the queue. A slow consumer is the usual source.

## Safe next steps
Suggest adding consumers once the slow one is understood.
