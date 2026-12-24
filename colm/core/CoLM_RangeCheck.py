import numpy as np
from ..utils import global_cache

def check_vector_data(varname, vdata, spv_in=None, largevalue=None):
    if global_cache.mpi.p_is_worker:
        if spv_in is not None:
            spv = spv_in
        else:
            spv = -1.0e36

        if np.any(vdata != spv):
            vmin = np.min(np.ma.masked_equal(vdata, spv))
            vmax = np.max(np.ma.masked_equal(vdata, spv))
        else:
            vmin = spv
            vmax = spv

        has_nan = np.any(np.isnan(vdata))

        if global_cache.mpi.p_iam_worker == global_cache.mpi.p_root:
            info = ''

            if has_nan:
                info += ' with NAN'

            if largevalue is not None:
                if max(abs(vmin), abs(vmax)) > largevalue:
                    ss = f'{largevalue:.2e}'
                    info += f' with value > {ss}'

            wfmt = '(Check vector data:' + varname + ' is in (' + str(vmin) + ',' + str(vmax) + ')' + info + ')'
            global_cache.logger.info(wfmt)

            # Assuming CoLMDEBUG is defined elsewhere
            # if nl_colm['CoLMDEBUG']:
            #     if len(info.strip()) > 0:
            #         mpi.CoLM_stop()
