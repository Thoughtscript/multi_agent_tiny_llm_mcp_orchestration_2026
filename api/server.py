"""A small REST API backed by fictional customer-support data."""

from aiohttp import web

ORDERS = {
    "ORD-1001": {"item": "Wireless headphones", "status": "Shipped", "delivery": "Expected in 2 days"},
    "ORD-1002": {"item": "Coffee mug", "status": "Delivered", "delivery": "Delivered yesterday"},
}
RETURN_POLICY = "Items may be returned within 30 days of delivery."


async def order(request: web.Request) -> web.Response:
    order_id = request.query.get("order_id", "").strip()
    if not order_id:
        raise web.HTTPBadRequest(text="order_id is required")
    if order_id not in ORDERS:
        raise web.HTTPNotFound(text=f"Order {order_id} not found")
    return web.json_response({"order_id": order_id, **ORDERS[order_id]})


async def policy(request: web.Request) -> web.Response:
    return web.json_response({"return_policy": RETURN_POLICY})


async def health(request: web.Request) -> web.Response:
    return web.Response(text="ok")


def create_app() -> web.Application:
    app = web.Application()
    app.add_routes([
        web.get("/api/orders", order),
        web.get("/api/return-policy", policy),
        web.get("/health", health),
    ])
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="0.0.0.0", port=8000)
