from typing import List, Union

import torch


class LossRecorder:
    """Per-step losses and their moving average.

    ``add`` takes a float or a 0-d tensor. A tensor stays on its device until a
    value is read, then every pending one is copied to the host in one transfer:
    an ``.item()`` a step would make the host wait for the GPU and leave the GPU
    idle while the next step is dispatched.
    """

    # Reads back by itself past this many, so a run that never logs holds few.
    MAX_PENDING = 64

    def __init__(self):
        self.loss_list: List[float] = []
        self.loss_total: float = 0.0
        self._last: float = 0.0
        self._pending: list[tuple[int, int, torch.Tensor]] = []

    def add(self, *, epoch: int, step: int, loss: Union[float, torch.Tensor]) -> None:
        if torch.is_tensor(loss):
            self._pending.append((epoch, step, loss.detach().reshape(())))
            if len(self._pending) >= self.MAX_PENDING:
                self.flush()
            return
        self.flush()
        self._record(epoch, step, loss)

    def flush(self) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        values = torch.stack([loss for _, _, loss in pending]).tolist()
        for (epoch, step, _), value in zip(pending, values):
            self._record(epoch, step, value)

    def _record(self, epoch: int, step: int, loss: float) -> None:
        if epoch == 0:
            self.loss_list.append(loss)
        else:
            while len(self.loss_list) <= step:
                self.loss_list.append(0.0)
            self.loss_total -= self.loss_list[step]
            self.loss_list[step] = loss
        self.loss_total += loss
        self._last = loss

    @property
    def last(self) -> float:
        """The latest loss added."""
        self.flush()
        return self._last

    @property
    def moving_average(self) -> float:
        self.flush()
        losses = len(self.loss_list)
        if losses == 0:
            return 0
        return self.loss_total / losses
