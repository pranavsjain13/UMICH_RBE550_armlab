import sys
import numpy as np

def parse_dh_param_file(dh_config_file):
    assert(dh_config_file is not None)
    f_line_contents = None
    with open(dh_config_file, "r") as f:
        f_line_contents = f.readlines()

    assert(f.closed)
    assert(f_line_contents is not None)
    # maybe not the most efficient/clean/etc. way to do this, but should only have to be done once so NBD
    dh_params = np.asarray([line.rstrip().split(',') for line in f_line_contents[1:]])
    dh_params = dh_params.astype(float)
    return dh_params


### TODO: parse a pox parameter file
#def parse_pox_param_file(pox_config_file):
#    return [], [] # M matrix, S list
# def parse_pox_param_file(pox_config_file):
#     assert(pox_config_file is not None)
#     f_line_contents = None
#     with open(pox_config_file, "r") as f:
#         f_line_contents = f.readlines()

#     assert(f.closed)
#     assert(f_line_contents is not None)
#     # maybe not the most efficient/clean/etc. way to do this, but should only have to be done once so NBD
#     M_matrix = np.asarray([line.split() for line in f_line_contents[1:5]], dtype=np.float32)
#     S_list = np.asarray([line.split() for line in f_line_contents[6:]], dtype=np.float32)
#     return M_matrix, S_list
import numpy as np

def parse_pox_param_file(pox_config_file):
    """
    Parses a PoX parameter file to extract the home configuration matrix (M)
    and screw axes (S list) for forward kinematics.

    Format Assumptions:
    - First 4 numeric lines after comments/whitespace → 4x4 M matrix
    - Remaining numeric lines → screw vectors (6 values each)

    @param pox_config_file: Path to the PoX config file
    @return: (M_matrix, S_list)
             - M_matrix: 4x4 numpy array (float32)
             - S_list: 6xN numpy array (float32)
    """
    assert pox_config_file is not None

    with open(pox_config_file, 'r') as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    # Parse M matrix from the first 4 lines
    M_matrix = np.array([list(map(float, line.split())) for line in lines[:4]], dtype=np.float32)

    # Parse screw axes from the remaining lines
    S_list = np.array([list(map(float, line.split())) for line in lines[4:]], dtype=np.float32).T  # shape: 6xN

    return M_matrix, S_list
