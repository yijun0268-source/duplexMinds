"""Keep all trainer ranks responsive while generation/evaluation is running."""

import time
from opcr_full.paths import read
from opcr_full.runtime.rpc import pending


def receive_request(directory, rank, distributed, pause=time.sleep):
    while True:
        item = [None]
        if rank == 0:
            if (directory / "STOP").exists():
                item[0] = {"stop": True}
            else:
                requests = pending(directory)
                if requests:
                    item[0] = {"request": str(requests[0]), "body": read(requests[0])["body"]}
        # Every rank participates in every short poll. Non-primary ranks must
        # not sit inside a collective throughout a long evaluation/rollout.
        distributed.broadcast_object_list(item, src=0)
        if item[0] is not None:
            return item[0]
        pause(.25)
