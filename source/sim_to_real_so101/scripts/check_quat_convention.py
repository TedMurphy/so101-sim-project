"""Follow-up: pos/rot live on the PARENT class (AssetBaseCfg.InitialStateCfg),
which ArticulationCfg.InitialStateCfg extends - print that one instead.
"""
import inspect
from isaaclab.assets import AssetBaseCfg
 
src = inspect.getsource(AssetBaseCfg.InitialStateCfg)
print(src)