# firmware/

The only digital code in the car: the MCU that loads the trained weights into the
digipots (or MDACs) and runs the calibration routine through its ADC. After loading, the
MCU can be unplugged and the car still drives (success criterion S2).
