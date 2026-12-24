from .CoLM_DataType import DataType
from ..utils import global_cache

class CoLM_Vars_2DForcing:
    def __init__(self, grid):
        datatype = DataType(global_cache.gblock)
        self.forc_xy_pco2m = datatype.allocate_block_data(grid)
        self.forc_xy_po2m = datatype.allocate_block_data(grid)
        self.forc_xy_us = datatype.allocate_block_data(grid)
        self.forc_xy_vs = datatype.allocate_block_data(grid)
        self.forc_xy_t = datatype.allocate_block_data(grid)
        self.forc_xy_q = datatype.allocate_block_data(grid)
        self.forc_xy_prc = datatype.allocate_block_data(grid)
        self.forc_xy_prl = datatype.allocate_block_data(grid)
        self.forc_xy_psrf = datatype.allocate_block_data(grid)
        self.forc_xy_pbot = datatype.allocate_block_data(grid)
        self.forc_xy_sols = datatype.allocate_block_data(grid)
        self.forc_xy_soll = datatype.allocate_block_data(grid)
        self.forc_xy_solsd = datatype.allocate_block_data(grid)
        self.forc_xy_solld = datatype.allocate_block_data(grid)
        self.forc_xy_frl = datatype.allocate_block_data(grid)
        self.forc_xy_hgt_u = datatype.allocate_block_data(grid)
        self.forc_xy_hgt_t = datatype.allocate_block_data(grid)
        self.forc_xy_hgt_q = datatype.allocate_block_data(grid)
        self.forc_xy_rhoair = datatype.allocate_block_data(grid)
        self.forc_xy_hpbl = datatype.allocate_block_data(grid)