# PCB Spiral Coil Design

A browser-based tool for designing **multilayer spiral PCB coils** and estimating their electrical properties. Enter the coil geometry and get the inductance, resistance and Q factor right away. It's useful for planar inductors, wireless power transfer coils and RFID/NFC antennas.

<img width="749" height="476" alt="Screenshot 2026-11-27 084544" src="https://github.com/user-attachments/assets/227d68ae-f837-41c2-aaeb-9443273783a5" />


## Features

- **Spiral coil design**: set the number of turns, trace width, trace spacing and inner/outer diameter
- **Multilayer support**: design coils that span several PCB layers
- **Electrical estimates**: inductance, DC resistance and Q factor
- **Quick adjustments**: step values up and down with the arrow buttons
- **Runs in the browser**: nothing to install

## Getting Started

1. Download or clone this repository:
   ```bash
   git clone https://github.com/Thaboish565/PCB-Spiral-Coil-Design.git
   ```
2. Open the project folder.
3. Open `index.html` in your web browser (Chrome, Edge or Firefox).

## How to Use

1. Enter the coil parameters:
   | Parameter | Description |
   |---|---|
   | Turns | Number of turns per layer |
   | Trace width | Width of the copper track |
   | Trace spacing | Gap between neighbouring turns |
   | Inner / outer diameter | Size of the spiral |
   | Layers | Number of PCB layers the coil uses |
2. Read the calculated inductance, resistance and Q factor.
3. Adjust the values until the coil meets your design target.

## Applications

- Planar inductors and transformers
- Wireless charging / wireless power transfer coils
- RFID and NFC antennas
- Inductive and proximity sensors

## Notes

Results are estimates from analytical formulas. Real-world values depend on the PCB material, copper thickness, layer spacing and nearby components, so check critical designs with measurements or field-solver simulation.

## Contributing

Suggestions and improvements are welcome. Open an issue or submit a pull request.

## Author

**Thaboish565**: [GitHub profile](https://github.com/Thaboish565)
