"""Select an integration without branching inside the TTT algorithm."""
def create_adapter(name, config):
    if name == 'gem':
        from .gem.adapter import GEMAdapter
        return GEMAdapter(config)
    if name == 'duomo':
        from .duomo import DuoMoAdapter
        return DuoMoAdapter(**config)
    raise ValueError(f'Unknown motion backbone: {name}')
