import ctypes


lib = ctypes.CDLL('/home/anonymous/dms/lib/clustering.so')


class NodeArray(ctypes.Structure):
    _fields_ = [("nodes", ctypes.POINTER(ctypes.c_int)),
                ("length", ctypes.c_int)]


class ClusterArray(ctypes.Structure):
    _fields_ = [("clusters", ctypes.POINTER(NodeArray)),
                ("length", ctypes.c_int)]


lib.do_clustering.restype = ClusterArray
lib.do_clustering.argtypes = [ctypes.POINTER(ctypes.c_int),
                              ctypes.POINTER(ctypes.c_float),
                              ctypes.c_int,
                              ctypes.c_float]


def node_array_to_list(node_array):
    return [node_array.nodes[i] for i in range(node_array.length)]


def do_clustering(edges, weights, threshold):
    len_edges = len(edges)
    len_weights = len(weights)
    if len_weights != len_edges // 2:
        raise ValueError('Incompatible array lengths')
    rs = lib.do_clustering((ctypes.c_int * len_edges)(*edges),
                           (ctypes.c_float * len_weights)(*weights),
                           len_edges,
                           threshold)
    return [node_array_to_list(rs.clusters[i]) for i in range(rs.length)]
