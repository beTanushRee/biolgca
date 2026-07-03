#include<stdlib.h>
#include<math.h>
#include<stdio.h>
#include "general.h"
#include "vertex.h"
#include "bond.h"
#include "vesicle.h"
#include "vertex.h"
#include "triangle.h"
#include "initial_distribution.h"
#include "energy.h"
#include "poly.h"
#include "io.h"
#include "sh.h"
#include "shcomplex.h"

ts_vesicle *initial_distribution_dipyramid(ts_uint nshell, ts_uint ncmax1, ts_uint ncmax2, ts_uint ncmax3, ts_double stepsize)
{
	ts_fprintf(stdout,"Starting initial_distribution on vesicle with %u shells!...\n",nshell);
	ts_bool retval;
	ts_uint no_vertices=5*nshell*nshell+2;	
	ts_vesicle *vesicle=init_vesicle(no_vertices,ncmax1,ncmax2,ncmax3,stepsize);
	vesicle->nshell=nshell;

	//retval = vtx_set_global_values(vesicle);
	retval = pentagonal_dipyramid_vertex_distribution(vesicle->vlist);
	retval = init_vertex_neighbours(vesicle->vlist);
	vesicle->vlist = init_sort_neighbours(vesicle->blist,vesicle->vlist);

   // retval = init_vesicle_bonds(vesicle); // bonds are created in sort_neigh
	retval = init_triangles(vesicle);
	retval = init_triangle_neighbours(vesicle);
	retval = init_common_vertex_triangle_neighbours(vesicle);
	retval = init_normal_vectors(vesicle->tlist);
	retval = mean_curvature_and_energy(vesicle);
    
	ts_fprintf(stdout,"initial_distribution finished!\n");
	if(retval);
	return vesicle;
} 