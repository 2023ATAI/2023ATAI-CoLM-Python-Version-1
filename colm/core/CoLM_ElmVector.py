import numpy as np
from .CoLM_DataType import Pointer
from . import CoLM_Utils
from ..utils import global_cache

class CoLM_ElmVector(object):
    def __init__(self) -> None:
        self.totalnumelm = 0
        self.eindex_glb = None
        self.elm_data_address = None

    def elm_vector_init(self, landelm, landpatch, landcrop):
        self.totalnumelm = 0
        numelm_worker = None
        vec_worker_dsp = None
        indexelm = None
        order = None

        if global_cache.nl_colm_default['CROP']:
            landpatch.elm_patch.build (landelm, landpatch, use_frac = True, sharedfrac = landcrop.pctshrpch)
        else:
            landpatch.elm_patch.build(landelm, landpatch, use_frac=True)

        if global_cache.mpi.p_is_worker:
            if global_cache.nl_colm_default['USEMPI']:
                pass
            else:
                if landpatch.numelm > 0:
                    self.eindex_glb = landelm.eindex

        if global_cache.mpi.p_is_master:
            if global_cache.nl_colm_default['USEMPI']:
                pass
            else:
                self.totalnumelm = landpatch.numelm
                self.elm_data_address = [Pointer()]
                self.elm_data_address[0].val = np.zeros(self.totalnumelm)

        if global_cache.nl_colm_default['USEMPI']:
            pass

        if global_cache.mpi.p_is_master:
            order = [ipxl for ipxl in range(self.totalnumelm)]
            eindex_glb, order = CoLM_Utils.quicksort (self.totalnumelm, eindex_glb, order)

            if global_cache.nl_colm_default['USEMPI']:
                pass
            else:
                self.elm_data_address[0].val[order] = [i for i in range(self.totalnumelm)]

        if numelm_worker is not None:
            del numelm_worker
        if vec_worker_dsp is not None:
            del vec_worker_dsp
        if indexelm is not None:
            del indexelm
        if order is not None:
            del order

    def elm_vector_final(self):
        if self.eindex_glb is not None: del self.eindex_glb
        if self.elm_data_address is not None: del self.elm_data_address
