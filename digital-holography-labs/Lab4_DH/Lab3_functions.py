import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
import scipy as sp

def FresnelFunction(H,W,z,wavelength,pp):
    # This function computes the Fresnel Kernel
    # Input parameters: 
    #     - H,W: Number of rows and columns of the Fresnel kernel
    #     - z: Propagation distance in meter
    #     - wavelength: wavelength in meter
    #     - pp: pixel pitch in meter
    # Output parameter:
    #     - hz: matrix of H rows and W columns of complex values of the Fresnel kernel

    hz=np.zeros([H,W]);

    # for images with an even number of columns and rows, the geometrical center is W/2+1,H/2+1
    # for images with an odd number of columns and rows, the geometrical center is np.ceil(W/2),np.ceil(H/2)
    xi=np.arange(-np.floor(W/2),np.floor(W/2))
    et=np.arange(-np.floor(H/2),np.floor(H/2))

    [Xi,Et]=np.meshgrid(xi,et)

    Xi=Xi*pp
    Et=Et*pp

    c1=1/wavelength/z/1j
    c2=1j*np.pi/wavelength/z

    hz=np.exp(1j*2*np.pi*z/wavelength)*c1*np.exp(c2*(Xi**2+Et**2))
    # the phase term exp(1j*2*np.pi*z/wavelength) will have no effect in intensity computation
    
    return hz

def FresnelFunctionFT(H,W,z,wavelength,pp):
    # This function computes the FT of the Fresnel function
    # Input parameters: 
    #     - H,W: Number of rows and columns of the Fresnel kernel
    #     - z: Propagation distance in meter
    #     - wavelength: wavelength in meter
    #     - pp: pixel pitch in meter
    # Output parameter:
    #     - FFT_hz: matrix of H rows and W columns of complex values of the FT of the Fresnel kernel

    FFT_hz=np.zeros([H,W]);

    u=np.arange(-1/2,1/2,1/W)
    v=np.arange(-1/2,1/2,1/H)

    [u,v]=np.meshgrid(u,v)

    u=u/pp # in m^-1
    v=v/pp # in m^-1

    jpilambdaz=1j*np.pi*wavelength*z

    FFT_hz=np.fft.ifftshift(np.exp(1j*2*np.pi*z/wavelength)
                            *np.exp(-jpilambdaz*(u**2+v**2)))
    # the phase term exp(1j*2*np.pi*z/wavelength) will have no effect in intensity computation
    
    return FFT_hz

def PropagationFresnel(U0,z,wavelength,pp):
    # This function computes the Fresnel propagation of the wave U on a distance z by choosing the method (b) or (c) to respect the Nyquist-Shannon theorem
    # Input parameters: 
    #     - U0: Wave to propagate
    #     - z: Propagation distance in meters
    #     - wavelength: wavelength in meters
    #     - pp: pixel pitch in meters
    # Output parameter:
    #     - hz: matrix of H rows and W columns of complex values of propagated wave

    H=U0.shape[0]
    W=U0.shape[1]

    z_lim=W*pp*pp/wavelength

    FFT_U0=np.fft.fft2(U0)
    
    if np.abs(z)>z_lim: #Algorithm (b)
        hz=FresnelFunction(H,W,z,wavelength,pp)
        FFT_hz=np.fft.fft2(hz)

        U_Fres=np.fft.fftshift(np.fft.ifft2(FFT_U0*FFT_hz))

        # print('The Fresnel kernel has been computed in the space domain')

    else: #Algorithm (c)
        FFT_hz=FresnelFunctionFT(H,W,z,wavelength,pp)

        U_Fres=np.fft.ifft2(FFT_U0*FFT_hz)

        # print('The Fresnel kernel has been computed in the frequency domain')
        
    return U_Fres