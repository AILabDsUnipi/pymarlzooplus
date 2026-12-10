"""Adapt explorer-specific APIs to explicit collection and learning stages."""


class ExplorerHooks:
    """Default no-op hooks for algorithms without an external explorer."""

    def __init__(self, explorer=None):
        self.explorer = explorer

    def episode_start(self, batch):
        return None

    def select_actions(self, actions, t, test_mode, observations):
        return actions

    def after_collection(self, batch, returns, t_env):
        pass

    def before_learning(self, batch):
        pass

    def after_learning(self, buffer, t_env):
        pass


class MavenHooks(ExplorerHooks):
    def episode_start(self, batch):
        noise = self.explorer.sample(batch["state"][:, 0])
        batch.update({"noise": noise}, ts=0)
        return noise

    def after_collection(self, batch, returns, t_env):
        self.explorer.train(batch["state"][:, 0], batch["noise"][:, 0], returns, t_env)


class EoiHooks(ExplorerHooks):
    def select_actions(self, actions, t, test_mode, observations):
        return self.explorer.select_actions(actions, t, test_mode, observations)

    def before_learning(self, batch):
        self.explorer.train(batch)


class IcesHooks(ExplorerHooks):
    def after_learning(self, buffer, t_env):
        self.explorer.train(buffer, t_env)


REGISTRY = {"maven": MavenHooks, "eoi": EoiHooks, "ices": IcesHooks}


def make_explorer_hooks(name, explorer):
    """Use explicit adapters while preserving each explorer's existing public methods."""
    return REGISTRY.get(name, ExplorerHooks)(explorer)
