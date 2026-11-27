from candies import OptDeps
from candies.interfaces.base import FileInterface, Interface, LiveInterface
from candies.interfaces.gmrt import GMRTFile
from candies.interfaces.sigproc import SIGPROCFile

__all__ = ["FileInterface", "GMRTFile", "Interface", "LiveInterface", "SIGPROCFile"]

if OptDeps.SHAZAM.installed:
    from candies.interfaces.spotlight import SPOTLIGHTLive

    _ = SPOTLIGHTLive
    __all__.append("SPOTLIGHTLive")
