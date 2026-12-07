#!/usr/bin/env python
# coding: utf-8




import numpy as np
import generic_potential_1
import matplotlib.pyplot as plt
import pandas as pd
from scipy import optimize
import scipy.integrate as integrate
import random
from scipy import interpolate, special

####Some definitions##
v2 = 246.2**2
mh=125.09
v=246.2
alpha=1/137
sinthw=np.sqrt(0.223)
g1=np.sqrt(4*np.pi*alpha/(1-sinthw**2))
g=np.sqrt(4*np.pi*alpha)/sinthw
Mplanck=2.4*10**18
cs=1/3**0.5 ##Sound speed constant


####This code uses an interpoaltion function for the number of degrees of freedom as function of temperature
###Data is obtained from https://member.ipmu.jp/satoshi.shirai/EOS2018
data = np.loadtxt( 'satoshi_dof.dat' )
Temperature_d=(data.T)[0][900:3900]
dof_d=(data.T)[1][900:3900]
#f = interpolate.interp1d(Temperature_d, dof_d)###"""the function works from T=[10e-4,1000]"""
g_star = interpolate.interp1d(Temperature_d, dof_d, kind='cubic')

def my_fun(modi):

    class model1(generic_potential_1.generic_potential):
        def init(self, ms = 50, theta = 0, muhs = 0, u = 100, mu3 = 0):
            self.Ndim = 2
            self.renormScaleSq = v2
            self.ms = ms
            self.theta = theta
            self.muhs = muhs
            self.u = u
            self.mu3 = mu3
            self.lamh = 1/(4*v2)*(mh**2+self.ms**2 + (mh**2 - ms**2)*np.cos(2*self.theta))
            #self.lams = 1/(2*self.u**2)*(mh**2*np.sin(self.theta)**2+self.ms**2*np.cos(self.theta)**2 + self.mu3*self.u + self.muhs*v**2/(2*self.u))
            self.lams = 1/(4*self.u**3)*(mh**2*self.u + ms**2*self.u + 2*self.u**2*self.mu3 + v**2*self.muhs - (mh**2-ms**2)*self.u*np.cos(2*self.theta))
            self.lammix = 1/(v*self.u)*(-(self.ms**2-mh**2)*np.sin(self.theta)*np.cos(self.theta) - self.muhs*v)
            self.muh2 = self.lamh*v2 + self.muhs*self.u + self.lammix/2*self.u**2
            self.mus2 = -self.mu3*self.u + self.lams*self.u**2 + self.muhs*v2/(2*self.u) + self.lammix/2*v2

        def forbidPhaseCrit(self, X):
            return any([np.array([X])[...,0] < -5.0])
            #return any([np.array([X])[...,0] < -5.0, np.array([X])[...,1] < -5.0])

        def V0(self, X):
            X = np.asanyarray(X)
            h, s = X[...,0], X[...,1]
            pot = -1/2*self.muh2*h**2 + 1/4*self.lamh*h**4 - 1/2*self.mus2*s**2 - 1/3*self.mu3*s**3 + 1/4*self.lams*s**4 + 1/2*self.muhs*h**2*s + 1/4*self.lammix*h**2*s**2
            return pot

        def boson_massSq(self, X, T):
            X = np.array(X)
            h, s = X[...,0], X[...,1]

           #####Scalar thermal masses, obtained from appendix of 1702.06124
            Pi_h = T**2*(g1**2/16 + 3*g**2/16 + self.lamh/2 + 1/4 + self.lammix/24)
            Pi_s= T**2*(self.lammix/6 + self.lams/4)

            ##Scalar mass matrix##
            a=3*h**2*self.lamh + s**2*self.lammix/2 - self.muh2 + s*self.muhs + Pi_h
            b=h**2*self.lammix/2 + 3*s**2*self.lams - 2*s*self.mu3 - self.mus2 + Pi_s
            cc=h*s*self.lammix  + h*self.muhs
            A=(a+b)/2
            B=1/2*np.sqrt((a-b)**2+4*cc**2)
            m1=A+B
            m2=A-B

            ####Gauge boson masses (Longitudinal)
            mWL = g**2*h**2/4 + 11/6*g**2*T**2
            ag=g**2*h**2/4 + 11/6*g**2*T**2
            bg=1/4*g1**2*h**2 + 11/6*g1**2*T**2
            ccg=-1/4*g1*g*h**2
            Ag=(ag+bg)/2
            Bg=1/2*np.sqrt((ag-bg)**2+4*ccg**2)
            mZL=Ag+Bg
            mPh=Ag-Bg


            M = np.array([m1,m2,g**2*h**2/4,h**2/4*(g**2+g1**2),mWL,mZL])
            if self.ms<mh:
                Mphys = np.array([mh**2,self.ms**2,g**2*v**2/4,v**2/4*(g**2+g1**2),g**2*v**2/4,v**2/4*(g**2+g1**2)])
            else:
                Mphys = np.array([self.ms**2,mh**2,g**2*v**2/4,v**2/4*(g**2+g1**2),g**2*v**2/4,v**2/4*(g**2+g1**2)])

            # At this point, we have an array of boson masses, but each entry might
            # be an array itself. This happens if the input X is an array of points.
            # The generic_potential class requires that the output of this function
            # have the different masses lie along the last axis, just like the
            # different fields lie along the last axis of X, so we need to reorder
            # the axes. The next line does this, and should probably be included in
            # all subclasses.
            M = np.rollaxis(M, 0, len(M.shape))
            Mphys = np.rollaxis(Mphys, 0, len(Mphys.shape))

            # The number of degrees of freedom for the masses. This should be a
            # one-dimensional array with the same number of entries as there are
            # masses.

            dof = np.array([1,1,4,2 , 2,1]) ##Longitudinal at the end


            # c is a constant for each particle used in the Coleman-Weinberg
            # potential using MS-bar renormalization. It equals 1.5 for all scalars
            # and the longitudinal polarizations of the gauge bosons, and 0.5 for
            # transverse gauge bosons.
            #c = np.array([1.5,1.5,1.5,1.5,1.5,1.5,1.5])
            c = np.array([1.5,1.5,1.5,1.5,1.5,1.5])

            return M, dof, c, Mphys

        def old_boson_massSq(self, X, T):
            X = np.array(X)
            h, s = X[...,0], X[...,1]


            #####Scalar thermal masses, obtained from appendix of 1702.06124
            Pi_h = T**2*(g1**2/16 + 3*g**2/16 + self.lamh/2 + 1/4 + self.lammix/24)
            Pi_s= T**2*(self.lammix/6 + self.lams/4)

            ##Scalar mass matrix##
            a=3*h**2*self.lamh + s**2*self.lammix/2 - self.muh2 + s*self.muhs + Pi_h
            b=h**2*self.lammix/2 + 3*s**2*self.lams - 2*s*self.mu3 - self.mus2 + Pi_s
            cc=h*s*self.lammix  + h*self.muhs
            A=(a+b)/2
            B=1/2*np.sqrt((a-b)**2+4*cc**2)
            m1=A+B
            m2=A-B

            ####Gauge boson masses
            mW = g**2*h**2/4 + 11/6*g**2*T**2
            ag=g**2*h**2/4 + 11/6*g**2*T**2
            bg=1/4*g1**2*h**2 + 11/6*g1**2*T**2
            ccg=-1/4*g1*g*h**2
            Ag=(ag+bg)/2
            Bg=1/2*np.sqrt((ag-bg)**2+4*ccg**2)
            mZ=Ag+Bg
            mPh=Ag-Bg


            M = np.array([m1,m2,mW,mZ])
            if self.ms<mh:
                Mphys = np.array([mh**2,self.ms**2,g**2*v**2/4,v**2/4*(g**2+g1**2)])
            else:
                Mphys = np.array([self.ms**2,mh**2,g**2*v**2/4,v**2/4*(g**2+g1**2)])

            # At this point, we have an array of boson masses, but each entry might
            # be an array itself. This happens if the input X is an array of points.
            # The generic_potential class requires that the output of this function
            # have the different masses lie along the last axis, just like the
            # different fields lie along the last axis of X, so we need to reorder
            # the axes. The next line does this, and should probably be included in
            # all subclasses.
            M = np.rollaxis(M, 0, len(M.shape))
            Mphys = np.rollaxis(Mphys, 0, len(Mphys.shape))

            # The number of degrees of freedom for the masses. This should be a
            # one-dimensional array with the same number of entries as there are
            # masses.

            dof = np.array([1,1,6,3])


            # c is a constant for each particle used in the Coleman-Weinberg
            # potential using MS-bar renormalization. It equals 1.5 for all scalars
            # and the longitudinal polarizations of the gauge bosons, and 0.5 for
            # transverse gauge bosons.
            #c = np.array([1.5,1.5,1.5,1.5,1.5,1.5,1.5])
            c = np.array([1.5,1.5,1.5,1.5])

            return M, dof, c, Mphys


        def fermion_massSq(self, X):
            X = np.array(X)
            h,s = X[...,0], X[...,1]
            mt=h**2/2
            M = np.array([mt])
            Mphys = np.array([v**2/2])

            # At this point, we have an array of boson masses, but each entry might
            # be an array itself. This happens if the input X is an array of points.
            # The generic_potential class requires that the output of this function
            # have the different masses lie along the last axis, just like the
            # different fields lie along the last axis of X, so we need to reorder
            # the axes. The next line does this, and should probably be included in
            # all subclasses.
            M = np.rollaxis(M, 0, len(M.shape))
            Mphys = np.rollaxis(Mphys, 0, len(Mphys.shape))

            dof = np.array([12])
            return M, dof, Mphys


        def approxZeroTMin(self):
            # There are generically two minima at zero temperature in this model,
            # and we want to include both of them.
            v = v2**.5
            #return [np.array([v,self.u]), np.array([-v,-self.u]),np.array([v,-self.u]),np.array([-v,self.u])]
            #return [np.array([v,self.u]), np.array([-v,self.u])]
            #return []
            return [np.array([v,self.u])]

        def theory_consistent(self):
            perturbative_limit=4*np.pi
            perturbativity=self.lamh<=perturbative_limit and self.lams<=perturbative_limit and self.lammix<=perturbative_limit
            positivity=(self.lamh>0) and (self.lams>0) and (self.lammix>-2*(self.lamh*self.lams)**.5)
            if perturbativity and positivity:
                print("Model is theoretically consistent \n")
                return True
            else:
                print("Model is NOT theoretically consistent \n")
                return False


        def print_couplings(self):
            print("Potential parameters are given by \n ")
            print("mus2=",self.mus2, "muh2=",self.muh2,"lamh=",self.lamh,"lams=",self.lams,"lammix=",self.lammix,"\n")
            print("Model parameters are \n")
            print("ms=",self.ms,"theta=",self.theta,"muhs=",self.muhs,"u=",self.u,"mu3=",self.mu3,"\n")

        def isEWSB(self):
            """Method to find the deepest minima of the potential at T=0"""
            n=20
            X_EW=np.array([v,self.u])
            minima=[]
            if self.muhs==0 and self.mu3==0:
                print("Model has a Z2 symmetry in the potential \n")
                print("isEWSB=True")
                return True
            for i in range(n):
                x1=np.random.uniform(0,4*self.Tmax)
                x2=np.random.uniform(-4*self.Tmax,4*self.Tmax)
                X0=self.findMinimum([x1,x2], T=0.0)
                if self.Vtot(X0,0)<=m.Vtot(X_EW,0):
                    break
            print("Global minimum found at X=",X0,"\n")
            delta_r=np.sum((X0-X_EW)**2)<1
            print("isEWSB=",delta_r,"\n")
            return delta_r






    def alpha_GW(Tnuc,Drho):
        ####This code gives the parameter alpha relevant for stochastic GW spectrum
     ##AS APPEAR IN FORMULA (8.2) OF 1912.12634
        num_dof=g_star(Tnuc)
        radiationDensity=np.pi**2/30*num_dof*Tnuc**4
        latentHeat=Drho
        return latentHeat/radiationDensity



    def trans_class(SymNR):
        """Classify the transition according to the following characteristics:
        ---------
        phi-sym: transition happens in the s-field direction
        phi-symNR: transition happens in the s-field direction (symmetry is not restored at T=1000)
        """
        SNR="sym"
        if SymNR==True:
            SNR="SNR"

        if dh>10 and ds>10:
            return "hs-"+SNR
        elif dh>10 and ds<1:
            return "h-"+SNR
        elif ds>10 and dh<1:
            return "s-"+SNR
        else:
            return "none"+SNR




    #modi=np.random.randint(0,len(df))
    #ms_val=df.iloc[modi].ms*(1+np.random.uniform(-.1,.1))
    #theta_val=df.iloc[modi].theta*(1+np.random.uniform(-.1,.1))
    #u_val=df.iloc[modi].u*(1+np.random.uniform(-.1,.1))
    #mu3_val=df.iloc[modi].mu3*(1+np.random.uniform(-.1,.1))
    #muhs_val=df.iloc[modi].muhs*(1+np.random.uniform(-.1,.1))


    ms_val=df.iloc[modi].ms
    theta_val=df.iloc[modi].theta
    u_val=df.iloc[modi].u
    mu3_val=df.iloc[modi].mu3
    muhs_val=df.iloc[modi].muhs

    for i in range(1):
        np.random.seed()
        #ms_val=np.random.uniform(1,v)
        #theta_val=np.random.uniform(-.266,.266)
        #u_val=np.random.uniform(-1000,1000)
        #mu3_val=np.random.uniform(-1000,1000)
        #muhs_val=np.random.uniform(-1000,1000)

        m=model1(ms = ms_val, theta = theta_val, muhs= muhs_val , u = u_val, mu3 = mu3_val)
        thbool=m.theory_consistent()
        m.print_couplings()
        Pih=g1**2/16 + 3*g**2/16 + m.lamh/2 + 1/4 + m.lammix/24
        Pis=m.lammix/6 + m.lams/4
        lamh_tilde=m.lamh - m.lammix**2/4/m.lams
        dict_out={'ms':m.ms,'theta':m.theta, 'u':m.u,"muhs":m.muhs,"mu3":m.mu3,
                  "lamh":m.lamh,"lams":m.lams,"lammix":m.lammix,
                  "muh2":m.muh2,"mus2":m.mus2,
                  "Pih":Pih,"Pis":Pis,"lamh_tilde":lamh_tilde}
        if thbool==True:
            dict_out.update({ "th_bool":thbool})
            try:
                alltrans=m.findAllTransitions()
                index=0
                count_trans=0
                alpha_list=[]
                dT_list=[]
                trans_types=[]
                for elem in alltrans:
                    if elem["trantype"]==1:
                        count_trans+=1
                        phi_stable=elem["low_vev"]
                        phi_meta=elem["high_vev"]
                        SymNR=np.sum(m.findMinimum([0,0],1000)**2)**0.5>10
                        dh,ds=abs(phi_meta-phi_stable)
                        trans_types.append(trans_class(SymNR))
                        Tnuc=elem["Tnuc"]
                        #Tc=elem["Tcrit"]
                        dT=abs(m.phases[elem["high_phase"]].T[0]-m.phases[elem["low_phase"]].T[-1])
                        dT_list.append(dT)
                        Delta_rho=m.energyDensity(phi_meta,Tnuc,include_radiation=True)-m.energyDensity(phi_stable,Tnuc,include_radiation=True)
                        alpha=alpha_GW(Tnuc,Delta_rho)
                        alpha_list.append(alpha)
                        Delta_pressure=m.Vtot(phi_meta,Tnuc) -m.Vtot(phi_stable,Tnuc)
                        vwformula=(Delta_pressure/Delta_rho)**0.5
                        xi_Jouguet=((alpha*(2+3*alpha))**0.5+1)/(3**0.5*(1+alpha))
                        v_calculable=vwformula<xi_Jouguet
                        dict_out.update({ "h_low_"+str(index):phi_stable[0],"s_low_"+str(index):phi_stable[1],
                                        "h_high_"+str(index):phi_meta[0],"s_high_"+str(index):phi_meta[1],
                                       "Tnuc_"+str(index):Tnuc,"dT_"+str(index):dT,"alpha_"+str(index):alpha,
                                       "vwf_"+str(index):vwformula,"xi_J_"+str(index):xi_Jouguet,
                                       "v_calculable_"+str(index):vwformula<xi_Jouguet})
                        index+=1
                relevant_index=alpha_list.index(max(alpha_list))
                dict_out.update({"num_FOPT":count_trans,"alpha_max":max(alpha_list),
                                 "dT_max":dT_list[relevant_index],
                                 "tran_type":trans_types[relevant_index]})

            except:
                continue

    return dict_out

if __name__ == "__main__":
    df = pd.DataFrame([{
        "ms": 133.0,
        "theta": 0.02,
        "u": 129.0,
        "muhs": -137.0,
        "mu3": 566.0,
    }])

    result = my_fun(0)
    print(result)

    pd.DataFrame([result]).to_csv("P2_result.csv", index=False)
