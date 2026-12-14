"""Continuum comparison by polynomial Galerkin integration on two triangles."""
from pathlib import Path
import sys
import math

import numpy as np
from numpy.polynomial.legendre import legvander, leggauss
from scipy.linalg import solve_toeplitz

from common import density, check, modes, save


class Kernel:
    def __init__(self, shape, degree, order):
        self.shape = shape
        self.edge = a = .5 if shape=="box" else 1.
        F = np.ones_like if shape=="box" else density
        x, w = leggauss(order)
        self.x, self.mu = a*x, a*w*F(a*x)
        check(sum(self.mu), 1., 1.e-14, 0.)
        # Orthonormal functions with the constant first and positive.
        self.degree = degree
        _, R = np.linalg.qr(np.sqrt(self.mu)[:,None]*legvander(x, degree))
        self.transform = np.linalg.inv(R)*np.sign(R[0,0])
        # Integrate only y<x and include the transposed triangle.
        self.inner,self.weights,self.F = x,w,F
        X = np.repeat(self.x, order)
        Y = (-a+.5*(self.x+a)[:,None]*(1+x)).ravel()
        self.left, self.right = self.basis(X), self.basis(Y)
        self.area = np.outer(self.mu*(self.x+a)/2, w).ravel()*F(Y)
        self.distance = X-Y
        self.first = self.matrix(self.distance)[:,0]
        self.M1 = self.first[0]
        self.M2 = self.matrix(self.distance**2)[0,0]
        self.J = 4*self.first[1:]@self.first[1:]
        exact = (1/3,1/6,1/45) if shape=="box" else (100/231,2/7,798244/11792781)
        check([self.M1,self.M2,self.J],exact,1.e-13,0.)
        z = self.x
        d = z*z+.25 if shape=="box" else (z**6-5*z**4+15*z*z+5)/16
        check(self.basis(z)@self.first,d,1.e-12,0.)

    def basis(self,x):
        return legvander(x/self.edge,self.degree)@self.transform

    def matrix(self, values):
        lower = self.left.T@((self.area*values)[:,None]*self.right)
        return lower+lower.T

    def symmetry(self,s):
        # Different nested integration from the triangle matrix. Apply T
        # directly to two functions and pair in both orders with dmu.
        def trial(x):
            return np.array([1+x,x**3-x+2*x**2])
        x = self.x[:,None]
        image = np.zeros((2,len(x)))
        for edge in (-self.edge,self.edge):
            step = (edge-x)/2
            y = x+step*(1+self.inner)
            u = s*abs(x-y)
            kernel = self.F(y)*(1-u)*np.exp(-u)
            image += (trial(y)*kernel*abs(step))@self.weights
        product = (trial(self.x)*self.mu)@image.T
        return abs(product[0,1]-product[1,0])

    def solve(self,s,rho):
        u = s*self.distance
        # Integrate the change from the rank-one constant kernel directly.
        change = np.expm1(-u)-u*np.exp(-u)
        T = self.matrix(change)
        linear = T[0,0]
        T[0,0] += 1
        least = np.linalg.eigvalsh(T)[0]
        asymmetry = self.symmetry(s)
        assert least>=-1.e-13 and asymmetry<1.e-13
        A = np.eye(len(T))+rho*T
        v = np.linalg.solve(A[1:,1:],-A[1:,0])
        coefficients = np.r_[1.,v]
        C_L = (A@coefficients)[0]
        C_R = A[0,0]
        gap = v@A[1:,1:]@v
        check(C_R-C_L,gap,2.e-15,1.e-12)
        assert 1<=C_L<=C_R<=1+rho
        check(A@coefficients,np.r_[C_L,np.zeros(len(v))],1.e-13,0.)
        if self.shape=="box":
            # Integrated Taylor series for 2 int_0^1 r exp(-sr) dr.
            box = 2*math.fsum((-s)**j/((2+j)*math.factorial(j)) for j in range(25))
            check(C_R,1+rho*box,2.e-14,0.)
        rms = np.linalg.norm(v)
        relative_shape = np.linalg.norm(v/(rho*s)-2*self.first[1:])/math.sqrt(self.J)
        second = self.matrix(change+2*u)[0,0]/s**2
        if s==.001 and rho==1:
            check([-linear/s,gap/s**2,rms/s,second],
                  [2*self.M1,self.J,np.sqrt(self.J),1.5*self.M2],0.,.005)
            assert relative_shape<.005
        return coefficients, dict(profile=self.shape,rho=rho,s=s,ell=s/rho,C_L=C_L,C_R=C_R,
            gap=gap,subtraction_defect=C_R-C_L-gap,first_R=-linear/s,
            first_L=(-linear+gap/rho)/s,second_R=second,gap_scaled=gap/(rho*s)**2,
            rms=rms,rms_scaled=rms/(rho*s),signed_relative_error=relative_shape,
            M1=self.M1,M2=self.M2,J=self.J,min_eigen=least,asymmetry=asymmetry)


def midpoint_box(s):
    # Reproduce the printed note's discrete rule, independently of Galerkin.
    u = s*np.arange(1024)/1024
    column = (1-u)*np.exp(-u)/1024
    right = 1+column[0]+2*column[1:]@(1-np.arange(1,1024)/1024)
    column[0] += 1
    response = solve_toeplitz(column,np.ones(1024))
    return 1/response.mean(),right,max(abs(response/response.mean()-1))


def main(folder):
    rows,book = [],[]
    for shape in ("box","smooth"):
        base = Kernel(shape,12,28)
        fine = Kernel(shape,20,44)
        for rho in (.25,1.,4.):
            for s in modes:
                _,first = base.solve(s,rho)
                _,row = fine.solve(s,rho)
                for key in ("C_L","C_R","gap","rms"):
                    row["change_"+key] = row[key]-first[key]
                rows.append(row)
        if shape=="box":
            for s in (.5,.1,.02,.005,.001):
                _,target = fine.solve(s,1.)
                left,right,peak = midpoint_box(s)
                book.append(dict(s=s,L1024=left,R1024=right,max_error_shape=peak,
                                 gap_scaled=(right-left)/s**2,
                                 L_bias=left-target["C_L"],R_bias=right-target["C_R"]))
    save(folder,"continuum",rows)
    save(folder,"note",book)


if __name__=="__main__":
    main(Path(sys.argv[1]))
