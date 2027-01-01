from threading import Thread
from time import sleep
from tools.v13.proto_retest import Barrier
import pytest


def test_timeout():
    b = Barrier()
    with pytest.raises(TimeoutError):
        b.wait(lambda: False, 0.01)


def test_late():
    b = Barrier()
    busy = []

    def worker():
        sleep(0.01)
        with b.event:
            busy.append(1)
            b.event.notify_all()

    t = Thread(target=worker)
    t.start()
    b.wait(lambda: len(busy) == 1, 1)
    t.join()
    assert busy == [1]
