import os
import glob
import subprocess

def mkrecdim(fl):
     subprocess.check_output('ncks -O --mk_rec_dmn t '+fl+' '+fl,shell=True)

if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='create time rec dim')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    mkrecdim(args.input)

