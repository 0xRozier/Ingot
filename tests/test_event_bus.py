"""Tests for the async EventBus."""

import asyncio

import pytest

from agents.base import EventBus, Event


@pytest.fixture
def bus():
    return EventBus()


@pytest.mark.asyncio
async def test_publish_subscribe(bus):
    received = []

    async def handler(event: Event):
        received.append(event)

    bus.subscribe("test_event", handler)
    bus.publish(Event(name="test_event", data={"key": "val"}, source="test"))

    # Run dispatcher for one iteration
    task = asyncio.create_task(bus.dispatch_loop())
    await asyncio.sleep(0.05)
    task.cancel()

    assert len(received) == 1
    assert received[0].data == {"key": "val"}
    assert received[0].source == "test"


@pytest.mark.asyncio
async def test_multiple_subscribers(bus):
    counts = {"a": 0, "b": 0}

    async def handler_a(event: Event):
        counts["a"] += 1

    async def handler_b(event: Event):
        counts["b"] += 1

    bus.subscribe("ping", handler_a)
    bus.subscribe("ping", handler_b)
    bus.publish(Event(name="ping"))

    task = asyncio.create_task(bus.dispatch_loop())
    await asyncio.sleep(0.05)
    task.cancel()

    assert counts["a"] == 1
    assert counts["b"] == 1


@pytest.mark.asyncio
async def test_no_subscribers(bus):
    # Should not raise
    bus.publish(Event(name="orphan"))

    task = asyncio.create_task(bus.dispatch_loop())
    await asyncio.sleep(0.05)
    task.cancel()


@pytest.mark.asyncio
async def test_handler_exception_does_not_crash(bus):
    received = []

    async def bad_handler(event: Event):
        raise ValueError("boom")

    async def good_handler(event: Event):
        received.append(event)

    bus.subscribe("test", bad_handler)
    bus.subscribe("test", good_handler)
    bus.publish(Event(name="test"))

    task = asyncio.create_task(bus.dispatch_loop())
    await asyncio.sleep(0.05)
    task.cancel()

    # good_handler should still have been called
    assert len(received) == 1
