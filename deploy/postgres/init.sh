#!/bin/sh
# Runs once, when the database volume is first created.
# Creates the read-only account that the agents' tools use. Migrations grant it table access.
# No `set` here: the image may load this file into its own startup script.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v ro_password="$POSTGRES_RO_PASSWORD" <<'SQL'
CREATE ROLE copilot_ro LOGIN PASSWORD :'ro_password';
ALTER ROLE copilot_ro SET default_transaction_read_only = on;
CREATE EXTENSION IF NOT EXISTS vector;
SQL
