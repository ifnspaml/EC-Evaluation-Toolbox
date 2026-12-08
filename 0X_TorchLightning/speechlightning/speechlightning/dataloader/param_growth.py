
from pytorch_lightning.callbacks import Callback


class ParamGrowthCallback(Callback):
    """
    Shuffles individual component indices of training data at epoch start.
    """
    def __init__(self, target_transform: str, target_params: str|list, schedule: list) -> None:
        super().__init__()

        self.target_transform = target_transform
        self.target_params = target_params
        self.schedule = schedule

        try:
            o = -1
            for i, val in self.schedule:
                assert i > o
                o = i
        except:
            ValueError('Expected schedule to contain ascending epochs.')

        #
        self.schedule.append([-1, None])

    def on_train_epoch_start(self, trainer, pl_module):

        # catch checkpoint reset
        while True:
            ep_goal = self.schedule[0][0]
            if (trainer.current_epoch > ep_goal) and not (ep_goal == -1):
                self.schedule.pop(0)
            else:
                break

        if trainer.current_epoch == ep_goal:
            [_, vals] = self.schedule.pop(0)
            if isinstance(self.target_params, str):
                setattr(trainer.datamodule.train_dataset.transforms[self.target_transform], self.target_params, vals)
            else:
                for target_param, val in zip[self.target_params, vals]:
                    setattr(trainer.datamodule.train_dataset.transforms[self.target_transform], target_param, val)