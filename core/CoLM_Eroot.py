import numpy as np
from .CoLM_Hydro_SoilFunction import soil_psi_from_vliq_array
from ..utils import global_cache

def eroot(nl_soil, trsmx0, porsl, psi0, rootfr, dz_soisno, t_soisno, wliq_soisno, tfrz,
          bsw=None, theta_r=None, alpha_vgm=None, n_vgm=None, L_vgm=None, sc_vgm=None, fc_vgm=None):
    roota = 1e-10  # must be non-zero to begin
    rootr = np.zeros(nl_soil)
    smpmax = -1.5e5

    mask = (t_soisno > tfrz) & (porsl >= 1e-6)
    # 计算s_node（向量化处理边界值）
    s_node = wliq_soisno[mask] / (1000. * dz_soisno[mask] * porsl[mask])
    s_node = np.maximum(s_node, 0.001)  # 替代max(..., 0.001)
    s_node = np.minimum(s_node, 1.0)  # 替代min(1., ...)
    # smp_node = np.zeros_like(s_node)# 3. 根据土壤模型计算smp_node（向量化分支处理）
    # if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
    # 向量化计算theta
    theta = s_node * (porsl[mask] - theta_r[mask]) + theta_r[mask]
    # 假设soil_psi_from_vliq已支持向量输入（若不支持需封装）
    smp_node= soil_psi_from_vliq_array(theta, porsl[mask], theta_r[mask], psi0[mask],
        [alpha_vgm[mask], n_vgm[mask], L_vgm[mask], sc_vgm[mask], fc_vgm[mask]])
    smp_node = np.maximum(smp_node, smpmax)
        # smp_node[vgm_mask[mask]] = smp_node_vgm  # 写回对应位置
    # 4. 计算rresis和rootr（向量化）
    rresis = (1. - smp_node / smpmax) / (1. - psi0[mask] / smpmax)
    rootr[mask] = rootfr[mask] * rresis

    roota = np.sum(rootr[mask])

     #使用向量不适用循环，提升速度
    # for i in range(nl_soil):
    #     if t_soisno[i] > tfrz and porsl[i] >= 1e-6:
    #
    #         s_node = max(wliq_soisno[i] / (1000. * dz_soisno[i] * porsl[i]), 0.001) #divide by zero
    #         s_node = min(1., s_node)
    #         # if global_cache.nl_colm_default['Campbell_SOIL_MODEL']:
    #         #     smp_node = max(smpmax, psi0[i] * s_node ** (-bsw[i]))
    #         if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
    #             smp_node = soil_psi_from_vliq(s_node * (porsl[i] - theta_r[i]) + theta_r[i], porsl[i], theta_r[i], psi0[i], [alpha_vgm[i], n_vgm[i], L_vgm[i], sc_vgm[i], fc_vgm[i]])
    #             smp_node = max(smpmax, smp_node)
    #         rresis[i] = (1. - smp_node / smpmax) / (1. - psi0[i] / smpmax)
    #         rootr[i] = rootfr[i] * rresis[i]
    #         roota += rootr[i]
    #     else:
    #         rootr[i] = 0.

    # Normalize root resistances to get layer contribution to ET
    rootr /= roota

    # Determine maximum possible transpiration rate
    etrc = trsmx0 * roota
    rstfac = roota

    del rresis
    del mask

    return rootr, etrc, rstfac

