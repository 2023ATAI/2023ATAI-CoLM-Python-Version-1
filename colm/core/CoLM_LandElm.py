# ------------------------------------------------------------------------------------
# DESCRIPTION:
#
#    Build pixel_set "land_elm".
#
#    In CoLM, the global/regional area is divided into a hierarchical structure:
#    1. If GRIDBASED or UNSTRUCTURED is defined, it is
#       ELEMENT >>> PATCH
#    2. If CATCHMENT is defined, it is
#       ELEMENT >>> HRU >>> PATCH
#    If Plant Function Type classification is used, PATCH is further divided into PFT.
#    If Plant Community classification is used,     PATCH is further divided into PC.
# 
#    "land_elm" refers to pixel_set ELEMENT.
# ------------------------------------------------------------------------------------
import numpy as np
from .CoLM_Pixelset import Pixelset_type
from ..utils import global_cache

def get_land_elm():
    print('Making land elements:')
    land_elm = Pixelset_type()

    land_elm.eindex = np.zeros(global_cache.mesh.numelm)

    land_elm.ipxstt = np.zeros(global_cache.mesh.numelm, dtype='int')
    land_elm.ipxend = np.zeros(global_cache.mesh.numelm, dtype='int')
    land_elm.settyp = np.zeros(global_cache.mesh.numelm, dtype='int')
    land_elm.ielm = np.zeros(global_cache.mesh.numelm, dtype='int')

    for i_elm in range(global_cache.mesh.numelm):
        land_elm.eindex[i_elm] = global_cache.mesh.mesh[i_elm].indx
        land_elm.ipxstt[i_elm] = 0
        land_elm.ipxend[i_elm] = global_cache.mesh.mesh[i_elm].npxl
        land_elm.settyp[i_elm] = 0
        land_elm.ielm[i_elm] = i_elm

    land_elm.nset = global_cache.mesh.numelm
    land_elm.set_vecgs()
    print('Total: ' + str(global_cache.mesh.numelm) + ' elements.')
    return land_elm
