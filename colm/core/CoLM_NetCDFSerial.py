# 读取nc文件
# import xarray as xr
from netCDF4 import Dataset
import datetime
import numpy as np

# 兼容两种运行方式:
# 1) 作为 colm.core 包内模块被导入 -> 使用相对导入;
# 2) 直接以脚本方式运行本文件 -> 无父包, 退回平级导入。
try:
    from . import CoLM_TimeManager
    from .CoLM_Utils import overload_decorator
except ImportError:
    import CoLM_TimeManager
    from CoLM_Utils import overload_decorator

class NetCDFFile(object):
    def __init__(self) -> None:
        self.filename = ''
        self.nc_file = None
        self.mode = 'r'

    def ncio_read_serial(self, filename, data_name, mode='r', type_read= 'default'):
        try:
            if filename == self.filename:
                if self.nc_file is None:
                    print(f"Error: file '{filename}' not found.")
                    return None
                if data_name in self.nc_file.variables:
                    var = None
                    if type_read == "float64":
                        var = self.nc_file.variables[data_name][:].astype(np.float64)
                        # var_data = np.array([f"{val:.16f}" for val in var.flat], dtype=object)
                        # var = var_data.reshape(var.shape)
                    elif type_read == "int":
                        var = self.nc_file.variables[data_name][:].astype(int)
                    else:
                        var = self.nc_file.variables[data_name][:]
                    return var
                else:
                    print(f"Error: Variable '{data_name}' not found in the file.")
                    self.nc_file.close()
                    return None            
            else:
                self.ncio_read_file(filename, mode)
                self.filename = filename

                if self.nc_file is None:
                    print(f"Error: file '{filename}' not found.")
                    return None

                if data_name in self.nc_file.variables:
                    var = self.nc_file.variables[data_name][:]
                    # var = float(var)
                    return var
                else:
                    print(f"Error: Variable '{data_name}' not found in the file.")
                    self.nc_file.close()
                    return None
        except Exception as e:
            print(f"Error accessing file {filename}: {e}")

    def ncio_inquire_varsize(self, filename, varname):
        self.ncio_read_file(filename, 'r')

        if self.nc_file is None:
            return None

        if varname in self.nc_file.variables:
            var = self.nc_file.variables[varname][:]
            return var.shape
        else:
            print(f"Error: Variable '{varname}' not found in the file.")
            self.nc_file.close()
            return None

    def ncio_read_file(self, filename, mode):
        try:
            if filename == self.filename and self.mode == mode and self.nc_file is not None and self.nc_file.isopen():
                return
            else:
                if self.nc_file is not None and self.nc_file.isopen():
                    self.nc_file.close()

            self.filename = filename
            self.nc_file = Dataset(filename, mode)
            self.mode = mode
        except FileNotFoundError:
            print(f"Error: File '{filename} 'not found.")

    def ncio_create_file(self, filename):
        try:
            if filename is not None:
                self.nc_file = Dataset(filename, "w", format='NETCDF4')
                self.mode = 'w'
                self.nc_file.setncattr('create_time', str(datetime.datetime.now()))
                # nc_file.enddef()

        except Exception as e:
            self.nc_file.close()
            print(f"An error occurred: file:{filename},{e}")

    def ncio_define_dimension(self, filename, dimname, dimlen):
        self.ncio_read_file(filename, 'a')

        if self.nc_file is None:
            return

        if dimname not in self.nc_file.dimensions:
            # If dimension doesn't exist, define it
            if dimlen == 0:
                self.nc_file.createDimension(dimname, None)  # Unlimited dimension
            else:
                self.nc_file.createDimension(dimname, dimlen)
            dimid = dimname

            # Define variable based on dimension name
            varid = None
            if dimname == 'lon':
                varid = self.nc_file.createVariable('lon', 'f4', [dimid])
                varid.long_name = 'longitude'
                varid.units = 'degrees_east'
            elif dimname == 'lat':
                varid = self.nc_file.createVariable('lat', 'f4', [dimid])
                varid.long_name = 'latitude'
                varid.units = 'degrees_north'
            elif dimname == 'lat_cama':
                varid = self.nc_file.createVariable('lat_cama', 'f4', [dimid])
                varid.long_name = 'latitude'
                varid.units = 'degrees_north'
            elif dimname == 'lon_cama':
                varid = self.nc_file.createVariable('lon_cama', 'f4', [dimid])
                varid.long_name = 'longitude'
                varid.units = 'degrees_east'

        

    def ncio_write_serial4(self, filename, dataname, wdata, dimname=None, compress=None):
        self.ncio_read_file(filename, 'a')

        if self.nc_file is None:
            return None

        if dataname not in self.nc_file.variables:
            if dimname is None:
                print('Warning: no dimension name for ' + dataname)
                return
            dimid = self.nc_file.dimensions[dimname].name

            if compress is not None:
                varid = self.nc_file.createVariable(dataname, 'i1', [dimid], zlib=True, complevel=compress)
            else:
                varid = self.nc_file.createVariable(dataname, 'i1', [dimid])

        # Write data
        self.nc_file.variables[dataname][:] = wdata
        

    def ncio_write_serial(self, filename, dataname, wdata):
        self.ncio_read_file(filename, 'a')

        if self.nc_file is None:
            return None

        if dataname not in self.nc_file.variables:
            self.nc_file.createVariable(dataname, 'i4')

        # Write data
        self.nc_file.variables[dataname][:] = wdata
        

    def ncio_write_serial5(self, filename, dataname, wdata, dim1name=None, dim2name=None, compress=None):
        self.ncio_read_file(filename, 'r+')

        # 变量已存在 → 直接写入
        if dataname in self.nc_file.variables:
            var = self.nc_file.variables[dataname]
            var[:] = wdata
            return

        # 变量不存在 → 创建
        if dim1name is None or dim2name is None:
            print(f'Warning: no dimension name for {dataname}')
            return

        self.nc_file._redef()
        if compress is not None:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name), zlib=True, complevel=compress)
        else:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name))
        self.nc_file._enddef()

        var[:] = wdata

    def ncio_read_period_serial_real8_2d(self, filename, dataname, timestt, timeend):
        # Check if the file exists
        # Allocate the output array
        rdata = None
        self.ncio_read_file(filename, 'a')
        if self.nc_file is None:
            return None

        varid = self.nc_file.variables[dataname]
        data = varid[:, :, timestt:timeend + 1]
        rdata[:, :, :] = data
        self.nc_file.close()

        return rdata

    def ncio_write_serial6(self, filename, dataname, wdata, dim1name=None, dim2name=None, dim3name=None, compress=None):
        self.ncio_read_file(filename, 'r+')

        # 变量已存在 → 直接写入
        if dataname in self.nc_file.variables:
            var = self.nc_file.variables[dataname]
            var[:] = wdata
            return

        # If variable doesn't exist, define it
        if dim1name is None or dim2name is None or dim3name is None:
            print('Warning: no dimension name for', dataname)
            return

        self.nc_file._redef()
        if compress is not None:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name, dim3name), zlib=True, complevel=compress)
        else:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name, dim3name))
        self.nc_file._enddef()

        var[:] = wdata

    def ncio_write_serial8(self, filename, dataname, wdata, dim1name, dim2name, dim3name, dim4name, compress):
        self.ncio_read_file(filename, 'r+')

        if dataname in self.nc_file.variables:
            var = self.nc_file.variables[dataname]
            var[:] = wdata
            return

        # If variable doesn't exist, define it
        if dim1name is None or dim2name is None or dim3name is None or dim4name is None:
            print('Warning: no dimension name for', dataname)
            return

        self.nc_file._redef()
        if compress is not None:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name, dim3name, dim4name), zlib=True, complevel=compress)
        else:
            var = self.nc_file.createVariable(dataname, 'f8', (dim1name, dim2name, dim3name, dim4name))
        self.nc_file._enddef()

        var[:] = wdata


    def ncio_put_attr(self, filename, varname, attrname, attrval):
        self.ncio_read_file(filename, 'r+')
        try:
            self.nc_file._redef()
            var = self.nc_file.variables[varname]
            var.setncattr(attrname, attrval)
            self.nc_file._enddef()
        except:
            print(f"Error: File '{filename} 'put attr error'.")

    def ncio_put_attr_str(self, filename, varname, attrname, attrval):
        self.ncio_read_file(filename, 'r+')
        try:
            self.nc_file._redef()
            varid = self.nc_file.variables[varname]
            varid.setncattr(attrname, attrval)
            self.nc_file._enddef()
        except:
            print(f"Error: File '{filename} 'put attr str error'.")

    def ncio_read_bcast_serial(self, filename, dimname):
        data = self.ncio_read_serial(filename, dimname)
        # if self.USEMPI:
            # CALL mpi_bcast (rdata, 1, MPI_INTEGER, p_root, p_comm_glb, p_err)
        return data
    

    def ncio_var_exist(self, filename, dataname):
        try:
            if filename == self.filename:
                if self.nc_file is None:
                    print(f"Error: file '{filename}' not found.")
                    return False
                if dataname in self.nc_file.variables:
                    return True
                else:
                    return False
            else:
                self.ncio_read_file(filename, 'r')
                self.filename = filename

                if self.nc_file is None:
                    print(f"Error: file '{filename}' not found.")
                    return False

                if dataname in self.nc_file.variables:
                    return True
                else:
                    return False
        except Exception as e:
            print(f"Error accessing file {filename}: {e}")

    def ncio_read_part_serial(self, filename, dataname, datastt, dataend):
        var = self.ncio_read_serial(filename, dataname)
        rdata = var[datastt[0]:dataend[0] + 1, datastt[1]:dataend[1] + 1]

        return rdata

    def ncio_get_attr(self, filename, varname, attrname):
        var = self.ncio_read_serial(filename, varname)
        attrval = var[attrname]
        return attrval

    def ncio_inquire_length(self, filename, dataname):
        """
        Inquires the length of a specific variable in a NetCDF file.

        Parameters:
        filename (str): The name of the NetCDF file.
        dataname (str): The name of the variable.

        Returns:
        length (int): The length of the specified variable's dimension.
        """
        length = 0
        self.ncio_read_file(filename, 'r')
        if self.nc_file is None:
            return 0
        
        dims = self.nc_file[dataname].shape
        if dims:
            length = dims[-1]
        return length
    
    def ncio_write_serial_time0d(self, filename, dataname, itime, wdata, dim1name=None):
        # Open the NetCDF file in write mode
        self.ncio_read_file(filename, 'a')
        try:
            # Try to get the variable ID
            var = self.nc_file.variables[dataname]
        except KeyError:
            # If the variable does not exist
            if dim1name is None:
                print(f'Warning: no dimension name for {dataname}')
                return

            # Get the dimension ID
            dim = self.nc_file.dimensions[dim1name]

            # Switch to define mode and define the variable
            self.nc_file.setncattr('format', 'NETCDF4')  # Ensure compatibility with NETCDF4
            var = self.nc_file.createVariable(dataname, np.float64, (dim1name,))
        
        # Write the data to the variable
        var[itime] = wdata

    def ncio_write_serial_time2d(self,filename, dataname, itime, wdata, dim1name, dim2name, dim3name, compress):
        self.ncio_read_file(filename, 'r+')
        if dataname not in self.nc_file.variables:
            # 变量不存在 → 必须提供 3 个维度名
            if dim1name is None or dim2name is None or dim3name is None:
                print(f'Warning: no dimension name for {dataname}')
                return

            # 获取维度 ID
            dimids = (dim1name, dim2name, dim3name)

            # 创建变量（支持压缩）
            if compress is not None:
                var = self.nc_file.createVariable(
                    dataname,
                    np.float64,
                    dimids,
                    zlib=True,
                    complevel=compress
                )
            else:
                var = self.nc_file.createVariable(
                    dataname,
                    np.float64,
                    dimids
                )
        else:
            # 变量已存在，直接获取
            var = self.nc_file.variables[dataname]

            # --------------------------
            # 写入数据（关键：索引对齐）
            # Fortran: (/1,1,itime/)
            # Python:  0-based → (0, 0, itime-1)
            # --------------------------
        var[0:wdata.shape[0], 0:wdata.shape[1], itime - 1] = wdata

    def ncio_write_serial_time3d(self, filename, dataname, itime, wdata, dim1name, dim2name, dim3name, dim4name, compress):
        self.ncio_read_file(filename, 'a')
        try:
            # 尝试获取变量ID
            try:
                varid = self.nc_file.variables[dataname]._varid
            except KeyError:
                if not (dim1name and dim2name and dim3name and dim4name):
                    print(f'Warning: no dimension name for {dataname}')
                    return

                # 获取维度ID
                dimid = []
                for dimname in [dim1name, dim2name, dim3name, dim4name]:
                    dimid.append(self.nc_file.dimensions[dimname].name)

                # 重新定义变量
                self.nc_file.set_auto_mask(False)
                if compress is not None:
                    var = self.nc_file.createVariable(dataname, np.float64, dimid, zlib=True, complevel=compress)
                else:
                    var = self.nc_file.createVariable(dataname, np.float64, dimid)

            # 将数据写入变量
            self.nc_file.variables[dataname][0:wdata.shape[0], 0:wdata.shape[1], 0:wdata.shape[2], itime:itime + 1] = wdata
        except Exception as e:
            print(f"An error occurred: file:{filename},dataname:{dataname}, {e}")

    def ncio_write_serial_time4d(self, filename, dataname, itime, wdata, dim1name, dim2name, dim3name, dim4name, dim5name, compress):
        self.ncio_read_file(filename, 'a')
        try:
            # 尝试获取变量ID
            try:
                varid = self.nc_file.variables[dataname]._varid
            except KeyError:
                if not (dim1name and dim2name and dim3name and dim4name and dim5name):
                    print(f'Warning: no dimension name for {dataname}')
                    return

                # 获取维度ID
                dimid = []
                for dimname in [dim1name, dim2name, dim3name, dim4name, dim5name]:
                    dimid.append(self.nc_file.dimensions[dimname].name)

                # 重新定义变量
                self.nc_file.set_auto_mask(False)
                if compress is not None:
                    var = self.nc_file.createVariable(dataname, np.float64, dimid, zlib=True, complevel=compress)
                else:
                    var = self.nc_file.createVariable(dataname, np.float64, dimid)

            # 将数据写入变量
            self.nc_file.variables[dataname][0:wdata.shape[0], 0:wdata.shape[1], 0:wdata.shape[2], 0:wdata.shape[3], itime] = wdata
        except Exception as e:
            print(f"An error occurred: file:{filename},dataname:{dataname}, {e}")

    @overload_decorator((ncio_write_serial_time0d, 6),
                        (ncio_write_serial_time2d, 9),
                        (ncio_write_serial_time3d, 10),
                        (ncio_write_serial_time4d, 11))
    def ncio_write_serial_time(result):
        return result

    def ncio_write_time(self, filename, dataname, time_component, adjust=None):
        """
        Python equivalent of the Fortran subroutine ncio_write_time.

        Parameters:
        filename (str): Path to the NetCDF file.
        dataname (str): Name of the data variable.
        time_component (list of int): Time components [year, month, day].
        itime (int): Time index (output).
        adjust (str, optional): Adjustment type ('HOURLY', 'DAILY', 'MONTHLY', 'YEARLY').
        """
        
        minutes = CoLM_TimeManager.minutes_since_1900(time_component.year, time_component.day, time_component.sec)
        
        if adjust is not None:
            adjust = adjust.strip()
            if adjust == 'HOURLY':
                minutes -= 30
            elif adjust == 'DAILY':
                minutes -= 720
            elif adjust == 'MONTHLY':
                minutes -= 21600
            elif adjust == 'YEARLY':
                minutes -= 262800
        
        self.ncio_read_file(filename, 'r+')
        itime = 1
        if dataname in self.nc_file.variables:
            time_var = self.nc_file.variables[dataname]
            time_dim = self.nc_file.dimensions['time']
            timelen = len(time_dim)

            if timelen > 0:
                time_file = time_var[:]
                while itime <= timelen:
                    if minutes == time_file[itime - 1]:  # Python 0 基索引
                        break
                    itime += 1
        else:
            if 'time' not in self.nc_file.dimensions:
                self.nc_file.createDimension('time', None)
            time_var = self.nc_file.createVariable(dataname, 'i4', ('time',))
            time_var.long_name = 'time'
            time_var.units = 'minutes since 1900-1-1 0:0:0'

        time_var[itime-1] = minutes
        return itime

    def realease(self):
        if self.nc_file is not None:
            self.nc_file.close()
            self.nc_file = None
