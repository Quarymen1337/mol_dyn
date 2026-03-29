class PDBParser:
    def __init__(self, file_path):
        self.atoms = []
        self._parse_file(file_path)
        
    def _parse_file(self, file_path):
        with open(file_path, 'r') as f:
            for line in f:
                if line.startswith(('ATOM', 'HETATM')):
                    atom_data = {
                        'record': line[0:6].strip(),
                        'serial': int(line[6:11].strip()),
                        'atom_name': line[12:16].strip(),
                        'alt_loc': line[16].strip(),
                        'res_name': line[17:20].strip(),
                        'chain_id': line[21].strip(),
                        'res_seq': self._parse_residue_number(line[22:26].strip()),
                        'icode': line[26].strip(),
                        'x': float(line[30:38]),
                        'y': float(line[38:46]),
                        'z': float(line[46:54]),
                        'occupancy': float(line[54:60]),
                        'temp_factor': float(line[60:66]),
                        'element': line[76:78].strip(),
                        'charge': line[78:80].strip()
                    }
                    self.atoms.append(atom_data)
    
    def _parse_residue_number(self, value):
        try:
            return int(value)
        except ValueError:
            return value
        
    def get_atom(self, serial_number):
        for atom in self.atoms:
            if atom['serial'] == serial_number:
                return atom
        return None
    
    def get_atoms_by_residue(self, res_name, chain_id=None, res_seq=None):
        result = []
        for atom in self.atoms:
            if (atom['res_name'] == res_name and
                (chain_id is None or atom['chain_id'] == chain_id) and
                (res_seq is None or atom['res_seq'] == res_seq)):
                result.append(atom)
        return result
    
    def get_coordinates(self, serial_number):
        atom = self.get_atom(serial_number)
        if atom:
            return (atom['x'], atom['y'], atom['z'])
        return None

    def list_all_atoms(self):
        return self.atoms