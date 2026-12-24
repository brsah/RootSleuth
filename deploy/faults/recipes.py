"""Faults that can be injected into the OpenTelemetry Demo 3.2.0.

Uses only the standard library, because it runs on the host next to the demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Recipe:
    """`flags` turns on built-in failures. `env` restarts one container with a wrong setting."""

    service: str | None
    fault_type: str
    explanation: str
    alert_service: str
    alert_title: str
    flags: dict[str, str] = field(default_factory=dict)
    env_service: str = ""
    env: dict[str, str] = field(default_factory=dict)
    limit_connections: bool = False
    change: tuple[str, str] | None = None  # (kind, description)
    lead_min: int = 8  # minutes between the fault and the alert


def _release(service: str, flag: str, variant: str, alert_service: str) -> Recipe:
    """A simulated bad release: restart the service with its built-in failure turned on."""
    return Recipe(
        service=service,
        fault_type="bad_deployment",
        explanation=f"A new release of {service} fails requests.",
        alert_service=alert_service,
        alert_title=f"High error rate on {alert_service}",
        flags={flag: variant},
        env_service=service,
        change=("deployment", "New release with feature work"),
    )


def _wrong_address(caller: str, variable: str, value: str) -> Recipe:
    return Recipe(
        service=caller,
        fault_type="misconfiguration",
        explanation=f"{variable} on {caller} points to an address that does not exist.",
        alert_service=caller,
        alert_title=f"High error rate on {caller}",
        env_service=caller,
        env={variable: value},
        change=("config", "Changed the upstream endpoint"),
    )


RECIPES: dict[str, Recipe] = {
    "payment-release": _release("payment", "paymentFailure", "75%", "checkout"),
    "catalog-release": _release("product-catalog", "productCatalogFailure", "on", "frontend"),
    "cart-release": _release("cart", "cartFailure", "75%", "frontend"),
    "ad-release": _release("ad", "adFailure", "on", "ad"),
    "recommendation-release": _release(
        "recommendation", "recommendationCacheFailure", "on", "recommendation"
    ),
    "email-memory": Recipe(
        service="email",
        fault_type="memory_leak",
        explanation="email keeps memory for every message until it runs out.",
        alert_service="email",
        alert_title="High memory use on email",
        flags={"emailMemoryLeak": "100x"},
        lead_min=25,
    ),
    "payment-timeout": Recipe(
        service="payment",
        fault_type="dependency_timeout",
        explanation="payment does not answer, so checkout can't charge cards.",
        alert_service="checkout",
        alert_title="Checkout requests are failing",
        flags={"paymentUnreachable": "on"},
    ),
    "shipping-timeout": Recipe(
        service="shipping",
        fault_type="dependency_timeout",
        explanation="shipping answers international requests far too slowly.",
        alert_service="checkout",
        alert_title="High latency on checkout",
        flags={"intlShippingSlowdown": "10sec"},
    ),
    "shipping-quote-address": _wrong_address("shipping", "QUOTE_ADDR", "http://quote-v2:8090"),
    "checkout-payment-address": _wrong_address("checkout", "PAYMENT_ADDR", "payment-v2:50051"),
    "recommendation-catalog-address": _wrong_address(
        "recommendation", "PRODUCT_CATALOG_ADDR", "product-catalog-v2:3550"
    ),
    "database-connections": Recipe(
        service="astronomy-db",
        fault_type="connection_pool_exhaustion",
        explanation="astronomy-db has no free connections left for the application.",
        alert_service="product-catalog",
        alert_title="High error rate on product-catalog",
        limit_connections=True,
    ),
    "nothing": Recipe(
        service=None,
        fault_type="none",
        explanation="No fault. The alert threshold was crossed for a moment.",
        alert_service="frontend",
        alert_title="Error rate above threshold on frontend",
    ),
}
