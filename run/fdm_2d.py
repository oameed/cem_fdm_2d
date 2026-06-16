######################################
### FINITE DIFFERENCE METHOD (FDM) ###
### by: OAMEED NOAKOASTEEN         ###
######################################

import os
import numpy as np

def rJSON(filename):
    import json
    with open(filename, 'r') as file:
        x = json.load(file)
    return x

def get_grid(params):

    #  a nodes' neighbors           grid's boundaries
    #                                      (2)
    #         (2)         |       --------------------
    #          O          |       |                  |
    #          |          |   (3) |                  | (1)
    # (3) o -- o -- o (1) |       |                  |
    #          |          |       --------------------
    #          o          |                (0)
    #         (0)         |       
        
    def get_nodes():
        nodes  = []
        Ny     = params[0][1]
        delta  = params[0][0]/Ny
        Nx     = int(1/delta)
        for     i in range(Nx+1):
            for j in range(Ny+1):
                nodes.append((i,j))
        return nodes, delta
    def get_neighbors(nodes):
        grid_neighbors = []
        for node in nodes:
            node_neighbors = []
            tmp            = [(node[0]  ,node[1]-1),
                              (node[0]+1,node[1]  ),
                              (node[0]  ,node[1]+1),
                              (node[0]-1,node[1]  ) ]
            for i in range(4):
                try:
                    index = nodes.index(tmp[i])
                except ValueError:
                    index = None
                node_neighbors.append(index)
            grid_neighbors.append(node_neighbors)        
        return grid_neighbors
    nodes, delta              = get_nodes()
    neighbors                 = get_neighbors(nodes)
    boundary_0d = [i for i in range(len(neighbors)) if neighbors[i].count(None) == 2]
    boundary_1d = [i for i in range(len(neighbors)) if neighbors[i].count(None) == 1]
    interior    = [i for i in range(len(neighbors)) if not i in boundary_0d + boundary_1d]
    return {'neighbors': neighbors, 'interior': interior, 'boundary_1d': boundary_1d, 'boundary_0d': boundary_0d, 'delta': delta}

def nodes_interior(neighbors, index, A):
    for i in index:
        A[i,i] += -4
        for j in range(4):
            A[i,neighbors[i][j]] += 1

def nodes_boundary(neighbors, index, A, G, delta, params):
    def impose_boundary_condition_dirichlet(index, value, G):
        G[index,0] += -value
    def impose_boundary_condition_neumann  (index, value, G, A, bnd_index, delta):
        neumann_neighbor        = [2,3,0,1]
        index_neumann           = neumann_neighbor[bnd_index]
        A[i    ,index_neumann] +=  1
        G[index,0            ] += -2*delta*value
    for i in index:
        node_boundary_index     = [x for x in range(4) if neighbors[i][x] == None     ]
        node_neighbors_interior = [x for x in range(4) if not x in node_boundary_index]
        A[i,i] += -4
        for j in node_neighbors_interior:
            A[i,neighbors[i][j]] += 1
        for bnd_index in node_boundary_index:
            boundary_type, boundary_value = params[1][bnd_index]
            if boundary_type     == 'dirichlet':
                impose_boundary_condition_dirichlet  (i, boundary_value, G)
            else:
                if boundary_type == 'neumann'  :
                    impose_boundary_condition_neumann(i, boundary_value, G, A, bnd_index, delta)

def visualizer(params,paths,v):
    def plotter(params,paths,filename,v):
        from matplotlib import pyplot as plt
        size_base  = 8
        cmap       = 'jet' # viridis or # plasma or # inferno or # magma or # cividis
        filename   = os.path.join(paths[0],filename + '.png')
        fig, ax    = plt.subplots(figsize=(size_base,params[0][0]*size_base))
        fig.subplots_adjust(left = 0, bottom = 0, right = 1, top = 1, wspace = 0, hspace = 0)
        ax.axis('off')
        ax.imshow (v, cmap = cmap)
        ax.contour(v, cmap = cmap)
        p,q        = np.gradient(v) # edge_order = 2
        ax.quiver(-q,p)
        fig.savefig(filename, format = 'png', transparent = True)
        plt.close(fig)
    def get_v_analytic(params, size):
        A    = 1
        B    = A*params[0][0]
        x,y  = np.meshgrid(np.linspace(0, A, num = size[1]),
                           np.linspace(0, B, num = size[0]) )
        v    = np.zeros(x.shape)
        Nval = [x for x in range(1,51)]
        for N in Nval:
            n = 2*N-1
            v = v + (1/(n*np.sinh(n*np.pi*A/B)))*np.sinh((n*np.pi/B)*(A-x))*np.sin((n*np.pi/B)*y)
        return v
    plotter(params,paths,'data',v)
    if params[0][2] == 'problem_1':
        v_analytic = get_v_analytic(params, v.shape)
        plotter(params,paths,'data_analytic',v_analytic)

def initialize_run():
    # params[0][0]: ratio of the grid's shorter edge to the longer edge
    # params[0][1]: number of divisions; applied to the shorter edge
    # params[0][2]: problem type
    # params[1][*]: boundary conditions 
    import argparse
    import shutil
    parser     = argparse.ArgumentParser()
    parser.add_argument('-p', type = str  , required = True)
    parser.add_argument('-v', type = str  , required = True)
    parser.add_argument('-r', type = float, default  = 0.5 )
    parser.add_argument('-n', type = int  , default  = 50  )
    args       = parser.parse_args()
    x          = rJSON(args.p + '.json')
    keys       = [k      for k   in x.keys()]
    boundaries = [x[key] for key in keys    ]
    params     = [[args.r,args.n,args.p],
                  boundaries      ]
    paths      = [os.path.join('..','experiments',args.v)]
    shutil.rmtree(paths[0], ignore_errors = True)
    for path in paths:
        os.makedirs(path)
    return params, paths

def main():    
    params, paths = initialize_run()
    
    grid          = get_grid(params)
    
    size          = len(grid['neighbors'])
    A             = np.zeros((size,size))
    G             = np.zeros((size,1   ))
    
    nodes_interior(grid['neighbors'], grid['interior'   ], A                          )
    nodes_boundary(grid['neighbors'], grid['boundary_1d'], A, G, grid['delta'], params)
    nodes_boundary(grid['neighbors'], grid['boundary_0d'], A, G, grid['delta'], params)
    
    V              = np.linalg.solve(A,G)
    
    V              = np.reshape  (V, [-1, params[0][1] + 1])
    V              = np.transpose(V, axes = [1,0]          )

    visualizer(params,paths, V)
    
    print("Finished!")

   
if __name__ == "__main__":
    main()
