from tkMessageBox import askyesno
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def yes_no(image,text):
    os.system('eog '+image)
    if askyesno('Check', text)==True:
        return True
    else:
        return False
#Button(text='Action', command=callback).pack()
