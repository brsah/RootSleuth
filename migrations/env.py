"""Alembic environment. The database URL comes from DATABASE_URL."""

from alembic import context

from copilot.config import Settings, load_dotenv
from copilot.vector.db import writer_engine
from copilot.vector.models import Base

load_dotenv()

if context.is_offline_mode():
    raise SystemExit("Offline migrations are not supported. Set DATABASE_URL and run again.")

engine = writer_engine(Settings.from_env())
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
