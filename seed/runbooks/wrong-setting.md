# Errors after a configuration change
Services: ad, cart, checkout, currency, email, frontend, payment, product-catalog, quote, recommendation, shipping, accounting, fraud-detection

## Symptoms
Errors start right after a setting changes, with no new release. Logs mention an unknown host, a refused connection, failed authentication, or a missing or invalid value.

## Checks
Compare the time of the change with the first error. Check that the wrong value in the log matches the setting that changed.

## Safe next steps
Ask the owning team to consider restoring the previous value.
