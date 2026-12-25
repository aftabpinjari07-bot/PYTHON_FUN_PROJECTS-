from base64 import b64decode
import time
import cv2
import numpy as np

chars = " .:-=+*#%@"
tiles = np.full((len(chars), 10, 8, 3), (19, 16, 15), np.uint8)
for i, symbol in enumerate(chars):
    cv2.putText(tiles[i], symbol, (0, 8), cv2.FONT_HERSHEY_PLAIN,
                .76, (198, 222, 240), 1, cv2.LINE_AA)

pixels = b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAALQAAABMCAAAAADhZ8KaAAAfJ0lEQVRoBS3BSa9t6ZYe5Pcd45tz1WvtvU8VcaK4Rdy8mdeQ"
    b"IH4Jv4CWhSUDQkJGlju2UpaRsgPYkmXL7sFfgAadxLJp4KaFXOXNdN4ibkScOOfsYtVzzu8b42UHyfMQz2z947/yidvu01Ve"
    b"p+0X6+FYbryGF0IppRQJGaWo1nVMmElJAxwJUjCD4GYG9J0pRWetRlDwDFCiFWe2AEAQkUh6i0wK7PqcZGr5LM7vn2Y3cazs"
    b"5xlmdfRuvIZ5560GrBAA51/+p7+3rmWzWS+ExbZU9DO2MDNSSECRRoOgFjSjUyHRKDMlkTBGGgmCbrQMmmozAyUIbkqC7mpJ"
    b"CBKNkEg1ATDzVs0ZAnI8nmrpFCn3DJKOYLZIYppCAAF2r37xh1/057Keb9et9Vuv/dwpCTCEYAYlyRQlSGSxSBAC4BRNAUsS"
    b"IZgZQMit1TATAALmEhNmChgRKXOmQEJQCmSmG1KIej0NdHqHWkFSKBnOmAJqVaAIlBe/+MUXL+3Rt4vlsrXZro+uB2BUmgI0"
    b"JkBIhkgSgJdMGTIpUmYIEeZqSWeKhNyiJfjMSAEpAqYk6JYJAhIEM0ZKNICSEPV4anTncmuHfQNIRhPNEC0iZBThNz/5vS8/"
    b"2eX7utlul5ndprQyc9CLJRBJR4hUkoiEOWFMQYQIww8IkcxAKVnhRMqoTDpJiUQmoRRM8AJIQKYAgjRJmcIztsvhpG7Wd4sl"
    b"Dk+NoFEtCONUEYHOk7b+6g9f3bxZ1e+eZm9fLRAojuWyY5bOQmhhzkgYlSklaGZEEgkDzahEgiAZATcFnHjmyoQZEIIXBJBN"
    b"RsiKZciolCFlxYBsTSiuGPanCf1m3cPi9DQRfJY1acpUNHgRt5/9la/W8w0v94f5j950gGBlu+mY7gqgBYtBgFs0RSLZESCY"
    b"sGcFmYqk0ZiRIAXCXGlIkYRSdEcmkCCUcKYIIWEACJipJtiVGC/HMW22nntM03BNEgBRw9DSkAF38A/+4D/6bOZ2edwPq5+8"
    b"5jQlfXGzKYAXpBABJ0iYRQWEZIeUAJiZBCMQAScBCRSemaUMSUpGwQgzKROOTIEAJAJIEhAtm2hm7XwY4GW5dl0PlxRAKDMl"
    b"xoDeJLoH//PXn7+ZKU8P57b88lUZh8bZctXTu3lPEZkyCG5mESQIWEYGzAhlwIohBQruEKAUSAhOMJvcEkbAlZk0ZKY5MwUa"
    b"s4k0ApSQMY1TcDa30nE8nhqpFDITkiJo5gYh+Df627uZ6uHxqvknO3NHRkZgttnNO3f9IGFe3DNAmEQJz5SRIN1NgiQrTkiZ"
    b"MCrBzgFFkkgUppQABKbcEUmKjJDhmcGodt5P7PvZwqQ4H6vcooYAecnWkqRZa0j+DcxW69l0OY/Rv9z1XbGMbGHdfN4XRSQz"
    b"ZLbYzJkVxZ2mFI3KbAl3IyGBSFmhBAhkZnpnkhKS4KYUQIkETBneIQLPCCX4LIbTwNXaYDlcp6nRjFFTP4hAMUhZr1Xg32ny"
    b"9WIcW6Sv151bSMykIRHXa7DMiiFnr3aegeKl6+hGSCQEukFJc8vW0LlkQFJQ0l2B/0/IPWFAyAwQlOaKFGmCUhlgO10wWy/V"
    b"FNfTJLqJSCBTqg1mCg1PxzHBP8rM4i2ss8iEW0uSggnKTNp8uzBNbbnqJKOyan6zLu6yYhRgpoSRiobelYlnoluCiKTRFGkO"
    b"IhKkIVnQEkln0Em0Np4rrGa3XNr5XLM1GSmBWes0VswcEQEOj0+XRv4dwxSC9UufxioiZKBa0EhzoZsVZDbrHEK0OpW7V5t+"
    b"VtDPehOsODMlR2ssPbMlJJqZRM8mcypFJ9AC7siEZQCCWcLMMY3X84hC+LznMLQMGTLxg1qn8XwMt2iwgut1qo1/yywkdDMD"
    b"QGQ2GahaYYauB2CWIRECc6oNixerohb9i9sO1vcFMJDMFL13RSgTpEQzCDBDyIqSEAqVQkpEyFwJep4udWrmCpghxQigXirY"
    b"avPCOD+daibdXNcpW+PfbW0SbT5XFkPUSJDIqaoUsStGM0kTKaI1GGzhrVW/eXXjNVm8YbFd9QqRdAeUGTCESMAhmAJWkDAC"
    b"KZCIFITiISRymlqMVRGgO8FoQkxpNu0fq/eo16lFio7L9w9N4B/X8ax51/VAhzZMScKoHxhq9l0xGHMSwbxGv2A66pjdYjWP"
    b"aRrDbXbz5m5VzFKkO4gMOgUJIAEyRbcIK1AmjWhV/kwB1FFza3G4v9QAjAIjNdaud12fHq/WtcskSpHM6+MxAP5xm861zGYz"
    b"wVRHm/ckBfdMy/NJNHOHUoDltfZzg8jGIiEiQ96vd+vCbruzptIVoyNhJBUiQBgZcGQapRSftYAbTUBGy5lNw3E/AgkQRDLu"
    b"73Pe5TBMDe3790MSkKCMFMA/jhgnzOddC4N8c7sqRDb3lhanh8NIM5oxpuy7SCak0gNsLVuDUtZ1Lu4+ubWQ9735zAEzJzKN"
    b"aU4yRIBQSrWpuOSUE4oEaXn58DjZzDPa1CRgur+fZn0MQ0uND4+T8JcIiOAftWeYL6z6zdJsvt0tXNM10dKtXa7NDDLG48ep"
    b"6yiaZH2PNpFqTdlaIsX565crBCCV9U2vdPdikQBpJAQ2GQlOjwetOivzjmaaKt2tXs+nKVMK1cOlhbEOUxLjhw8jkDUAELBZ"
    b"X0gQ/JtEJkoRt5/fccjFdt1rPIxZ5Q64F2dmjA/vr6U3mGV2fYfLqZvH6dJabWEQy+rmbkGYwcvMIn2xWXmEDIJTMtU0J3X6"
    b"9iNv5uxWq47Q1MwQ5/0pLc/XpuKXy3BRUQpQOx0nugkkzaws5p1TJP87qKHvDLMXn7+cZ5p7VzQ2VTjppiwe50ttw8RimYLN"
    b"Zj3Ox24ex1MdpxpQwrvNbuHWlRSzBm31alcgiaApYVSDKYaHb5+6Fy+W3TNKmXE5TaFsMTyexL6vY5tkjDDAmali8M7ohGjm"
    b"lhD/dkajeVeWu5d3684U8s5aa2Eecpsu6Hk+XC7ntlj2Dlm/6MzaKGdmTjUzRhTrZoXmvTcxpRqzl7veqAShTNIRYEzn/bn6"
    b"9mZpgBEWrX38MEarVRgnFudwbZzNlSJglET6Yjszy5ZyN0aIf78OxKj5en3zYt0ZAaOjnQ6xnJ2OYAQLpvGyP2qzW809QtGa"
    b"z2YGeqF8VtpEAy0DsE4RjWxtdre0UpApCKJZJk05DVOU5dJSAi1Px1anGPePV58XwRCt5mzZRWsJI9t1gs1Xi1nHSNJcmQL/"
    b"QRt7XmK+Wd+8XFlGsDizPr0flsvTvmWy65DQ9TiyW2xXcR1nc9p8YVYWyx7pFsm8jooE4ZBCRs22rPO5IROgQKYIKFtttuiI"
    b"TGXG4XFQu5yHlj6bM6gpVF7dIFoLOnJ6OETZrFAWFjIztpow/vfe77rLtLzbrm+WOp+qzZZxGmut9Dq1GKYy7wiMx/1p8u2O"
    b"Y+x2RSbOb263MwYVsDgPIIwCRHM3ehe1dDSjUiARMkAyRNLMkO18HCJjPD6c1BfvZy5qmBq2K0kZ0DgMp0twvrB+WRASMkJm"
    b"/Gur7RLXtny5WWwW7fGhleV6+vAYvI7KFtnCC8HU+P7jmTdvVt4tFz7frfvi/Wq76AwS1OQEqGd0MyoVCcDNEAFztnBScrQm"
    b"WPEYjsdzeB7uD6103Wq3MABRh+MgOBLUOEwNCOusFCgzo6Wsn/G/vr2pp/TV7bo3SRHelfH+48jraBnIVFeqEHn97buh3H2+"
    b"dQJ+82LlQLd7sVvOC9WCDhHGhCBzRoJKkAAz6W6t0QC6WkvRrT49jHRN+/sT594t1zNj1Kle7o9VGaHZfDpNAlLIZ4JQ1iu3"
    b"+ZJ//e5uOJpbt15meI9zJU73x+D5FC2U8tvl/lAz6+manM0LYZu3nyzhy5vNord+t52zplkkSAOYja5EMYUgGCECkGhMuCla"
    b"ZE2dT9U51Xral9uZF4rejvuxXYeo998PvHt1/H4iIEWmQMFXn952gvG/ffli3EuBze3MjNf3J2q8trx+9/2QKfr67e7b70ZB"
    b"KVi/6Jy2ebOOXN8u16uO3Xq7mbsYjV5MSc+WELyQVCRIwBAiAabMyWzj6TyN4YwmDSdbdW45DW08PJ2nzGxPjxOWmynWS8d0"
    b"2Q8hAbIy7yiBf/3uxXBkTOxnvZPj+/tLbVCOh9OUgq/fvtZv340pAejufvRqaTX7nLie5/KmL11ns1c3RVMtbm40U7Qm8yLR"
    b"BCnlhSkgQQHwgjaeDkNNpWSMgBkxHQ6V8fTtd1dBEQma3/7kzaqr998cputlSoAABfK/ub2ZjlQwK4q7ju/fX+S9Ra3DdUrb"
    b"fPGa7z5OlyEFllc///GbtYbr4ViRsdiZre6WZXu3KcrLObv1poNyqjI6BDMiM2nEM4l6RlcbDg8XMMYRfe8koOl8v1ep99/e"
    b"jwAEEfDdl29ff7q8vt9fH777cG3CX+J/uV5mFArD/qTlrB6bW1ms+6jT/pt3A3zz9jPL+ptvBgF+9/OffvbJKi77/f6iJKrd"
    b"vtp2tn21Kjqfsluue2SmSBFKGABJhDshMUUlMB4P14yoxyPWi65zsB32p5rt+M27a+KZQMDWb16++erT7noZ9r/73cfDpeGZ"
    b"wL+6KObedXHZfz/crsfD6rPtZrvydnr49s++DhNef7me++9+NwoxlC9+9MWP36xsvP/6oQ3nKWe79Xa36Ge7Tac0I5w1aJRI"
    b"RIIwSABonmEQlRmXw9NF01CvVxbrd0vy+t1D6Hg4H04NICQRhK/f/v7PX/f03L97f//N704BCOJ/MYeVMp9d7t8/tfXtqmw/"
    b"fX272S71+Nt//6/f366n4/zTVfHzVYrrh+Orzz59+8Un8+H+4ymm82lQmd3czGGv3sxJGoKWmYLciMwUzSg8c6tRXMpsl/15"
    b"mi7HS2YotXy5qu36NOD69TdDZLKfecZYfYax+/wXP30x72fYPx733/723TkhgX91M0eFa/j49cF2n3z24vbubunzWTz+5pd/"
    b"sd8thfkG4/C4r9HqaVx/9rNf/PTlIk/HUcPj+8cRq1e3vZf57nYGGEOkUinzkqkUaJRYqIx0zwDzdH+s48OhERm22G3y4VBt"
    b"bo9/8durwP7V27UO39zP3uB9/eT3fvRyvegwXY8fnp7+/NsqAfxr23m9hnF6+N1x+fbNJz9+tdgtLKPtf/erj9Vpq3lhnP/8"
    b"zw5NStv+7D/7wy/XHYZT87Z//2F/ytXNbtWVzd2mB6gkgJRkBUmTSCBVXCEAKUDn/bUe3x3RsdVuNbfrQ2x2m/z23/zyxH59"
    b"8/rNdvrNr+7LLZ7ixeefvH37Yonp/PDd+fzvfz1CAP+rdT+NPvfzu99ed29v737yZrmaMRGHb/7DxxYqNy/Wuh7+7b/eh8D1"
    b"F1999Xs/2hVkpIbT0/2HxzOWtzfzeV9ubj2NNFCZSpjgTJkzE0YIlKHVWsfLOO3vL96pxmY9XMdh/vrT5flX/+rfHe3Fj14t"
    b"O3/4d98NcKS//OLt28/frHQ+PX17PP3y16ME8m86auvmdnn3bfdqM1+9/PKzBSXn8O6X76Yatri51fH+T395TMFuf/6zz754"
    b"e1MAqF2veTk8fbgfVy9ulr2vNrO+LzQjkCFIgFKlIOnMAAG3Wqf905Vtf2zGNrXluuV8ud6scfz63/zbD3X79pON1Q9/cd8A"
    b"sHv5s59//uJmmZfz4bv7/Z//ehDM+UeoQSN1+A67LrH+6e/fOuhd+/hnv9pHpq1vyvXDf/jNKRN++wf/yc8+v+2RAhWJ83F4"
    b"en/gcrValFLmu01JuoHKDIEwiKa0DiFnJA1Z94+XNjwNqWgZZbFYbba7TdHw4c//nz+9x/aLt7P48BcfGwCff/qLX3y6XM/j"
    b"dDh8//HxV18P7Jc9/wEPF6Pgeb7KjGX7+RcvCkrB/le/fRpr43yly+ndu8sw5OL1L/7jr94sC5SgkXk+T+P+4SIsdovZYrvs"
    b"DCgOUNmCoFOmlDsSRrV0a5f9/no9X5raWOHd4vZ2t17MnTr9+l/96XfT9sVuxv2v76tg81df/virz9e9Tcen4/3Hh199fS0v"
    b"Ptvwf7KH03zZYRxUr6ls/vKrL3edG4eP339/f2o2W7Rzba3efxevf/zFF1+8XBRDyoxo+w8X5XWsh9js1tu7BdzhniARQUig"
    b"QTAkQDoqOD4ertP+mMzaGuddf3d3ezOjSeN3f/b1b/e328I8ffc4TtndfvnTt5+8XlteH56Ghw8PX39zLW9+fMN/6B+Pi5td"
    b"9/iRGOtUBb/57Eevlpb1/PjwcV/pFsPQlIf9/POfvHl5My/WuRIG5NP7SXIfv/tYXtzuXm4cRjIAEM0sgsQPMkmASOH64Wmo"
    b"T2e3OsrKvHS3d7e7mQmK0/e/+c2jd9TxWOxyf97+9MtPPnm96+P6dJyuH94/ff3NUD756pb/M+8Pq5cvl9f781Qvx3PpsHz9"
    b"o7e7eWE7P37/NCmnFrUlrNu9frVar3vJnZLAePwwCfNFvP/+aotXX77uDaEUSaTMo4EEkQLNVGHC8HQazh+PppqlL7R+vti9"
    b"vu2Uwvjw/vF0Htr0cNwthsf25vffbtabpdXj43l4fP/+4f1j7V5/dcN/FB/3qzcv5rx82E/T6TTfdDZbr7cvb5c2HI/DOFye"
    b"Tpp14nx7+2LTd8UiQOtc2Q5Pxwpa5/X8dOo+//ELIxUtrbhCpJoIkBJJQ6VnjE/7y/VhD0XOFkUCFm8+u+sRaRgOl8v9w+U6"
    b"xKyDz+7ebvpVz3Z4qnX//f3Hb+4nzj/72Zb/WB+vty/v1rgcHh+H2voZM2nLt5/uemdcnobpYa/ljFxu5uvd3BSRkkqJdvnw"
    b"cbBionN6PPZf/vSlGrus8uLIJJkhGA0CYEjzVoen43C8f6oGzJYlI1p/d3uztrS+xzi28/EypNFmy66s59ZZux6Pw/n+/ft3"
    b"j1fNXv/4deE/0f344tOXi+lcr0/H62ieqUxfbxeL3c0iB2GcvC9A16vMPQIUlBoeD7KsLa0UcPw4bL54u1VDl0GDARItE3wG"
    b"QSTT2PL6cD6/exhJunlvaFPY8sWrHo7ZuovpeFGyJx3p2wWzne5P7fS4P73/+pxl/fbLLfi/Xj6015+8XGE8TxoOH68JKmEk"
    b"+sX65bYrgHXFBYI0ZgKKmMb9r9/FfG7R4N1yYc23L3Zzg1EwSGAGDIIRAiUSyQwNH86Xbx+yUAgtNktMNctq1aGdctOXMk6z"
    b"0hXSwd4iMy4fny5P799frtew1esX203H/+V46F5tNzf98HhxDvcXiXkZRVM0rNar3WbuZVFgJiMVAcT1WNvx+49XzmZKK/Pt"
    b"ZrmYua8WbgUClSITjJA7UjQBFJjTdD2Np28es/fWEquXd24OMyCu+zPVbyhnTkN6Wa6u+2EQz1fVx3cXkb5+se7nhX//2t3e"
    b"rpbLrl1rTq1lm9r0uG80kxI+W69LjfWShARFBEznfaiO1wnzuXyz7BfLRef9fF5gDpBKCXTWquIIGgRQsLyez8O0/+6puWVD"
    b"d3u7mi1nSBTU62XMBr+eA8oms77Pcbw01eysjUl66Z008W/ni9er1bJzy2xDurXTZbhM7XKx3aYQbRrrNNisY4QUUnDWIyJk"
    b"CJpxebf0flmu2t70RuKZBChhzAQBmCMhJAxtOJ8vhw+HSkPD8vW2FCeFYjJGra0dDhPdETVkRALIjJaly+bzLqoi+Pfq3ee3"
    b"czcaJBlQHy8Z07g/+JvXPfN0uk7jaZQralIh2PJm00WwOCn5fNWz66Mu75ZKg9xaCI4IQjQlaBSoSJC6PJ3H08d943Jxvdpi"
    b"t+no8y4TdJOUGoeAFNfjJDoFyDlUlZ4VxWs1iH+c27d3M0uYRCuArpdLi1rD1yuf+WVUXJ8eByKbdxorbfFiUwiQjkC/mjMZ"
    b"rey2JaZ0czYhWRgCnBkAkWaUBOrycK3nx1Ngu7vsm9Y3Hd0Kk5ZZlj0xDplTbeO1gaUQ0zlQ01BcUtTubk7+4253N+8sZBBo"
    b"hOl8RFGCaLbsqqjzw74WJ2azeh1pNp+XYhD4zNyV8Plm4VRrNAOglp0r6VSmAIlGIMJ4uT8OY23Brs8W6Hqal1JQylTZFxDR"
    b"pBRFIFvm9f6ieNZ1+MHybkH+j7vXt8UsQAkE6BZBSnCH6qXOlhyOVxVDsPOIjJjN3RAA3GIY5KWbLZcumDETNCgFCMWRygQh"
    b"mEERxvOHc01jI8IZFaR1jrSuRIiEdz41mhVDqo5jxKkyLsfJCzC/Wc9nBfwf3r7ddVSKEKmEOUlkTes9LyfN5mjTmIV1khe3"
    b"1tAXo8Y0GLM1rjbLzhkJKxYhKpNUwgoTmSIThCkJ5fn+Ek3K3pp5jGkoc8+gu2dCSWNaaZNBMGaNmFLt9HAtvfnydrfozPh3"
    b"v/h03RsEuqUSgDvNcmoyQjBmTudzOKyopVvIVUUL64w0pi/XMwMVoCMFqslAkCaBoKAETSEir0+XViNV2NixBZrN3AjrO9YW"
    b"VQC8RFBphowgc2qX/bjY9rNlb5Hm/HuffLrtCYJuIQhyV4JQBJ3PoDgf26xzNwfifElT0Gy5mpkAwb1QZi1JZMCZYspoTiEF"
    b"EhkwZtJyOl3HoYrMxr4zi0nuxWy+WWA4DVNkCiCgBMBMWpvaNEY371cbH67ZOf/pzd2yUAk3NTOaEaiNxaNZQQpw1kNd9dnK"
    b"kjk+nWQoTlsue8sQDCoFUGSKRpoBETK6OTJDZooQCZnV4ZR5vqQxQ945M2BGdOvNjNPYNA1pkDLJbOg9arZRJMy9mELFyf99"
    b"PuuKZYVDSdIoWjYZIboyE12nCX02nxVFTE1TrHrAC6Fs6CBzywhkWnFCVDaYaAZBmTBmSqQxx+sUw9DobhHFkDBC4HI7twji"
    b"fKjGiBbmSJt1MUYbwshuZtnUr+aa+H+sCtwy8f8zyjpkSgSpQGYpoCuydGwhIK+x6iEvUITYM0RHBClzz5Y0CAiYAWAEOmZk"
    b"OiG182FsEWnmSi8kkaHCbrvuJeRUk4jpMtCJZ25SSiKRSq5uZuOZ/9tmLjElPpPMmTACKZJQmjUYSpHojtZAIuWWKCUiBO/Y"
    b"EoaWNNCgTNkzRdAgIOFGmRIKMc6HQWhNdLI4vTNFTJWL3cqABIls18sEg7Kp2DNEwGAWXKxwvfJP+gJJEIp7hMwAkEgZyKju"
    b"Iae5RHdgquaUSHPLKiNACKRSNIMAKmBOhAilAJFmppSS1o6HMbPWtGJWgOKkYapWutmyg9iZIlIAsk3nSSk3ZGPXL7z6vGvn"
    b"C/8FiR9IVkwpGCESKRgJFY8EnZFwN7arvBgAt4ykmRIg/hINCjpTZkKKRKZAAEYIgHscDkMixqCRFFgn711g5vx2ZbJOEQKM"
    b"aHWaGtXCO096VxClZ4xX/ssUEqRAJwA6I0RBMgNLsdZEoxIEC8fmMybMMkWCAp9lgKDATDolGlIQLRMQAYGQ4J7n83WMHBsJ"
    b"mrGYANIs2ux25TRThCQ4p0kw6nrBckbRgEBhm678v5WZICma8ZllhCQrZhS8oAYdIBVCYWveM9JLiASQMgKZMCIlkAAICs9o"
    b"AhUySqAEp+rpMGRMjQK9ONzVmtzhi+3cAfOsaZn0CBmUtbEYQYCRRE4D/6UiAJjJDASJCKVkxQGYMyuMghfUcCOVJGQESEAC"
    b"JJAmQQII0qBMkUYAGQknRLOUs03nw6hsjYB83kWjo6UVX24KCLqpyplpkqCQBMgRSZMA1Cv/RcIkwIoDkuCZyJS5USiuTBgA"
    b"s6xZnEZkwpAwgMyQAFphyCABZOfImjIzSplN5hRpJaKwTeenEZyqFOrmRU3GZ96t1miy4kiguDIBIQMIY1I1S8kE2C78Z2mO"
    b"JKw3pDJhEBSiGQjrlHhGQCGYG4wZLGhypJWoognmFKiUjHBDRtIIKKSUGayQVFCJ4fFK1DEi0S9mSClhKKtVryZzA/hMmYCI"
    b"liIARWNXMiS1gX8CM8GKi8xMAWb6AY0gHDRmgpQA0AAqsrCZAcYIEKAZhRQEgmbIhJGSQpRIK85UpAhcn4LjUKcES9dZZjEq"
    b"bLWZU24gM41KmVtCtYkCM0X3DGRE5Z+YU7LCoCkhkaYEIQpG0ihANFNKZkoyA1RhuiOSEtwAZkoQzAxKyQhYJn7A4oyEGg15"
    b"PUYOTRUmurmCJjX0222x4pnIdENm6RjKqSZBpNyglpIY/D/pRUkBZgAhQpDcUiApmkACIDJFS9HUZMWU5mhpBgkgIBAp7xgS"
    b"INGYCRKiMxKmBlcO52ttGdX6TMgdBCh0q/WsGCLINIeyFLRUbTIIQDFFC4me/L/CCpBBp0SDqBToSNEpCYKBEE2gM8WCKbuO"
    b"kTRFWPGIBIEkHQlHwogWBoigZ5AQ6AiRau1yjpiq9WgpetboXOyWm2XPVkEkIJo7WlqGCJlgxqwhmCf/ecBIAkTCSBCZpEGi"
    b"mZAtzUiJBMwsA0bRHRkiMlE6RAJQyjuPYMIMaEkkTUYFnhmISDoyrsdxqkl3wRiRPqO89OtZ8axgAqIRQALQMyphboiWoBr/"
    b"GQEY9YygEaQIkoAAZQrugEgBRiQgmbkxQ0SGSoeWIKGwzjKRCdIgIAkaRIApM6WMyhxOrU6ZMMEg0SjC5ts5AREJGoEUoASR"
    b"QohmbmpJtOA/N4MgiYRo5gYZ0wAloNpEI5B4RkOgeKQRToA0NbgrU+5Awk2iMhJuyJRACASQaQYBUEa7ZlwaniVhfWHpCHTL"
    b"mULuUMqQINBaCoiMlECjklS2/xeL3y/y2C3znQAAAABJRU5ErkJggg=="
)
base = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_GRAYSCALE)
base = np.clip((base.astype(float)-53)/164, 0, 1)
y, x = np.indices(base.shape, dtype=np.float32)
rng = np.random.default_rng(4)
dx, dy = rng.normal(size=(2, *base.shape))
delay = rng.random(base.shape) * .55


def render(t):
    t %= 12
    opening = np.clip((t-1.9)/.68, 0, 1)
    blink = max(np.exp(-((t-b)/.12)**2) for b in (5.4, 9.1))
    closed = max(1-opening*opening*(3-2*opening), blink)
    light = base.copy()
    for cx, cy, width in [(36, 39, 33), (151, 39, 29)]:
        iris_x = 39 if cx == 36 else 150
        weight = np.clip((26 - abs(x-iris_x))/10, 0, 1)
        weight *= np.clip((13 - abs(y-36))/5, 0, 1)
        shifted = cv2.remap(base, x + 5.5*weight, y + .9*weight,
                            cv2.INTER_LINEAR)
        light[weight > 0] = shifted[weight > 0]
        u = (x-cx)/width
        arch = np.maximum(0, 1-u*u)
        lower = cy + 11*arch
        lid = lower - (23*(1-closed))*arch
        skin = .62 + .19*arch - .012*(y-cy)
        mask = np.clip((y-cy+15*arch)/3, 0, 1)*np.clip((lid-y)/2, 0, 1)
        mask *= np.clip(arch*5, 0, 1)*min(1, closed*6)
        light += mask*(skin-light)
        light *= 1-.96*np.exp(-((y-lid)/1.35)**2)*np.minimum(1,arch*6)
    u = y / 59
    sway = 3.2*np.sin(np.pi*t/3) + .75*np.sin(np.pi*t/1.5)
    center = 108 - 39*np.sin(2.12*u) + sway*u**2
    for offset, length, width in [(0, 1, 3.0), (-4.3, .86, .6), (4.3, .95, .9)]:
        distance = abs(x-center-offset*(1-.55*u))
        radius = width*np.maximum(0, 1-(u/length)**2)
        strand = np.clip(radius+.5-distance, 0, 1)*(u<length)
        light *= 1-.96*strand
    idx = np.rint(light.clip(0,1)*9).astype(np.uint8)
    if t < 2 or t > 11:
        scatter = np.clip(1-(min(t, (12-t)*2)-delay)/1.44, 0, 1)**2
        xx = np.rint(x+dx*scatter*53).astype(int)
        yy = np.rint(y+dy*scatter*30).astype(int)
        valid = (xx>=0)&(xx<180)&(yy>=0)&(yy<76)
        grid = np.zeros_like(idx)
        np.maximum.at(grid, (yy[valid], xx[valid]), idx[valid])
        idx = grid
    return tiles[idx].transpose(0,2,1,3,4).reshape(760,1440,3)


def main():
    title = "ASCII Eyes"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1080, 570)
    paused = full = False
    last = time.perf_counter()
    t = 0
    try:
        while True:
            now = time.perf_counter()
            if not paused:
                t += now-last
            last = now
            cv2.imshow(title, render(t))
            key = cv2.waitKey(max(1, 33-int((time.perf_counter()-now)*1000))) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)<1:
                break
            if key == 32:
                paused = not paused
            if key in (70,102):
                full = not full
                cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, int(full))
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
