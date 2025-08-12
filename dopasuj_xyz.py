import numpy as np
import sys
import os
from collections import Counter
from pathlib import Path

# ==============================================================================
# === FUNKCJE POMOCNICZE (bez zmian) ===
# ==============================================================================

def get_rotation_matrix(axis, theta):
    axis = np.asarray(axis); axis = axis / np.linalg.norm(axis)
    a = np.cos(theta / 2.0); b, c, d = -axis * np.sin(theta / 2.0)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                     [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                     [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])

def calculate_dihedral(p0, p1, p2, p3):
    b0 = -1.0 * (p1 - p0); b1 = p2 - p1; b2 = p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1; w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w); y = np.dot(np.cross(b1, v), w)
    return np.degrees(np.arctan2(y, x))

def read_xyz(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            num_atoms = int(lines[0]); comment = lines[1].strip()
            atoms = []; coords = []
            for line in lines[2:2 + num_atoms]:
                parts = line.split()
                if len(parts) < 4: raise IndexError
                atoms.append(parts[0])
                coords.append([float(x) for x in parts[1:4]])
            return atoms, np.array(coords), comment
    except (FileNotFoundError, ValueError, IndexError):
        print(f"BŁĄD: Problem z odczytem lub formatem pliku '{filename}'"); sys.exit(1)

def write_xyz(filename, atoms, coords, comment):
    with open(filename, 'w') as f:
        f.write(f"{len(atoms)}\n{comment}\n")
        for atom, coord in zip(atoms, coords):
            f.write(f"{atom:4s} {coord[0]:12.8f} {coord[1]:12.8f} {coord[2]:12.8f}\n")

def align_coords_3_atoms(ref_coords, target_coords, ref_indices, target_indices):
    p1, p2, p3 = ref_coords[ref_indices]; q1, q2, q3 = target_coords[target_indices]
    translation = p1 - q1; target_coords_tr = target_coords + translation
    q1_tr, q2_tr, q3_tr = target_coords_tr[target_indices]
    a1 = p2 - p1; a1 /= np.linalg.norm(a1)
    a2_temp = (p3 - p1) - np.dot(p3 - p1, a1) * a1; a2 = a2_temp / np.linalg.norm(a2_temp)
    a3 = np.cross(a1, a2); A = np.vstack([a1, a2, a3]).T
    b1 = q2_tr - q1_tr; b1 /= np.linalg.norm(b1)
    b2_temp = (q3_tr - q1_tr) - np.dot(q3_tr - q1_tr, b1) * b1; b2 = b2_temp / np.linalg.norm(b2_temp)
    b3 = np.cross(b1, b2); B = np.vstack([b1, b2, b3]).T
    rotation_matrix = A @ B.T
    coords_to_rotate = target_coords_tr - p1
    return (rotation_matrix @ coords_to_rotate.T).T + p1

def get_manual_partition(total_atoms, filename):
    print(f"\n--- Definiowanie grup w pliku: {filename} ---")
    unassigned_atoms = set(range(total_atoms)); partitions = []; mol_num = 1
    while unassigned_atoms:
        print(f"\nPozostałe, nieprzypisane atomy (indeksy 1..N): {sorted([i + 1 for i in unassigned_atoms])}")
        prompt = f"Podaj numery atomów dla grupy nr {mol_num} (lub ENTER dla reszty): "
        user_input = input(prompt)
        if not user_input.strip():
            if unassigned_atoms:
                partitions.append(list(unassigned_atoms)); unassigned_atoms.clear()
            break
        try:
            indices = [int(i.strip()) - 1 for i in user_input.replace(',', ' ').split()]
            if not all(idx in unassigned_atoms for idx in indices):
                print("BŁĄD: Podano już przypisany lub nieprawidłowy atom."); continue
            partitions.append(indices); unassigned_atoms.difference_update(indices); mol_num += 1
        except ValueError: print("BŁĄD: Proszę podać prawidłowe numery."); continue
    return partitions

def get_anchor_indices(prompt, max_index, num_expected=None):
    """Pobiera od użytkownika 2, 3 lub 4 numery atomów do kotwiczenia."""
    while True:
        try:
            raw_input = input(prompt)
            indices = [int(i.strip()) - 1 for i in raw_input.replace(',', ' ').split()]
            if num_expected:
                if len(indices) != num_expected:
                    print(f"Błąd: Proszę podać dokładnie {num_expected} numery atomów."); continue
            elif not (2 <= len(indices) <= 4):
                print("Błąd: Proszę podać 2, 3 lub 4 numery atomów."); continue
            
            if not all(0 <= i < max_index for i in indices):
                print(f"Błąd: Numery atomów muszą być w zakresie od 1 do {max_index}."); continue
            return indices
        except ValueError: print("BŁĄD: Proszę podać numery jako liczby całkowite."); continue

def define_custom_order_with_ranges(original_atoms, original_coords):
    total_atoms = len(original_atoms)
    while True:
        print(f"\nPodaj nową kolejność dla wszystkich {total_atoms} atomów. Możesz używać zakresów (np. '1-24').")
        prompt = "Twoja nowa kolejność: "
        user_input = input(prompt)
        new_order_map = []
        try:
            parts = user_input.split()
            for part in parts:
                if '-' in part:
                    start, end = map(int, part.split('-'))
                    if start >= end: raise ValueError
                    new_order_map.extend(range(start, end + 1))
                else: new_order_map.append(int(part))

            if len(new_order_map) != total_atoms: print(f"BŁĄD: Podano {len(new_order_map)} numerów, a oczekiwano {total_atoms}."); continue
            if set(range(1, total_atoms + 1)) != set(new_order_map): print(f"BŁĄD: Numery powtarzają się lub są spoza zakresu 1-{total_atoms}."); continue
            
            print("\nOK, kolejność prawidłowa. Przestawiam atomy...")
            zero_based_map = [i - 1 for i in new_order_map]
            final_atoms = [original_atoms[i] for i in zero_based_map]
            final_coords = original_coords[zero_based_map]
            return final_atoms, final_coords
        except ValueError: print("BŁĄD: Nieprawidłowy format. Sprawdź swoje zakresy i numery."); continue

# ==============================================================================
# === GŁÓWNA LOGIKA SKRYPTU ===
# ==============================================================================

def main():
    print("--- Skrypt do sortowania i dopasowywania struktur XYZ ---")
    start_file_in = input("Podaj nazwę pliku START: ")
    end_file_in = input("Podaj nazwę pliku END: ")

    # Krok 1: Centrowanie
    print("\n>>> Krok 1: Centrowanie struktur <<<")
    start_atoms, start_coords_orig, start_comment = read_xyz(start_file_in)
    start_coords = start_coords_orig - start_coords_orig[0]
    end_atoms, end_coords_orig, end_comment = read_xyz(end_file_in)
    end_coords = end_coords_orig - end_coords_orig[0]
    if len(start_atoms) != len(end_atoms): print("\nBŁĄD: Różna liczba atomów!"); sys.exit(1)
    
    # Krok 2: Identyfikacja i automatyczne parowanie grup
    print("\n>>> Krok 2: Identyfikacja i automatyczne parowanie grup <<<")
    start_partitions = get_manual_partition(len(start_atoms), start_file_in)
    end_partitions = get_manual_partition(len(end_atoms), end_file_in)
    if len(start_partitions) != len(end_partitions): print("\nBŁĄD: Różna liczba grup w plikach."); sys.exit(1)
    molecule_pairs = [(i, i) for i in range(len(start_partitions))]
    print("\nAutomatycznie sparowano grupy: " + ", ".join([f"{p[0]}->{p[1]}" for p in molecule_pairs]))

    # Krok 3: Dopasowywanie w parach w celu znalezienia mapy atomów
    print("\n>>> Krok 3: Dopasowywanie atomów w parach <<<")
    final_atom_map = {}
    for start_mol_idx, end_mol_idx in molecule_pairs:
        # ... (logika dopasowywania w parach, bez zmian) ...
        start_indices = start_partitions[start_mol_idx]; end_indices = end_partitions[end_mol_idx]
        print(f"\n--- Przetwarzanie pary Start[{start_mol_idx}] -> End[{end_mol_idx}] ---")

        prompt = f"Podaj 2, 3 lub 4 atomy kotwiczące z grupy Start[{start_mol_idx}] (numery globalne): "
        anchor_start = get_anchor_indices(prompt, len(start_atoms))
        prompt = f"Podaj odpowiadające im {len(anchor_start)} atomy z grupy End[{end_mol_idx}]: "
        anchor_end = get_anchor_indices(prompt, len(start_atoms), num_expected=len(anchor_start))
        
        aligned_coords_fragment = None
        if len(anchor_start) == 2:
            p1, p2 = start_coords[anchor_start]; q1, q2 = end_coords[anchor_end]
            temp_end_coords = end_coords + (p1 - q1)
            vec_ref = p2 - p1; vec_target = temp_end_coords[anchor_end[1]] - temp_end_coords[anchor_end[0]]
            axis = np.cross(vec_target, vec_ref)
            angle = np.arccos(np.dot(vec_target, vec_ref) / (np.linalg.norm(vec_target) * np.linalg.norm(vec_ref)))
            if np.linalg.norm(axis) > 1e-6:
                rot_mat = get_rotation_matrix(axis, angle)
                aligned_coords_fragment = (rot_mat @ (temp_end_coords - p1).T).T + p1
            else: aligned_coords_fragment = temp_end_coords
        elif len(anchor_start) == 3:
            aligned_coords_fragment = align_coords_3_atoms(start_coords, end_coords, anchor_start, anchor_end)
        elif len(anchor_start) == 4:
            temp_aligned = align_coords_3_atoms(start_coords, end_coords, anchor_start[:3], anchor_end[:3])
            d_ref = calculate_dihedral(*(start_coords[anchor_start]))
            d_target = calculate_dihedral(*(temp_aligned[anchor_end]))
            angle_diff = np.radians(d_ref - d_target)
            rot_axis = temp_aligned[anchor_end[2]] - temp_aligned[anchor_end[1]]
            final_rot_mat = get_rotation_matrix(rot_axis, angle_diff)
            pivot_point = temp_aligned[anchor_end[1]]
            aligned_coords_fragment = (final_rot_mat @ (temp_aligned - pivot_point).T).T + pivot_point
            
        available_end_indices = list(end_indices)
        for s_idx in start_indices:
            s_coord = start_coords[s_idx]; s_element = start_atoms[s_idx]
            best_dist, best_e_idx = float('inf'), -1
            for e_idx in available_end_indices:
                if s_element == end_atoms[e_idx]:
                    dist = np.linalg.norm(s_coord - aligned_coords_fragment[e_idx])
                    if dist < best_dist: best_dist, best_e_idx = dist, e_idx
            if best_e_idx != -1:
                final_atom_map[s_idx] = best_e_idx; available_end_indices.remove(best_e_idx)
    
    if len(final_atom_map) != len(start_atoms): print("BŁĄD KRYTYCZNY: Nie zmapowano wszystkich atomów!"); sys.exit(1)
    sorted_end_atoms = [end_atoms[final_atom_map[i]] for i in range(len(start_atoms))]
    sorted_end_coords = np.array([end_coords[final_atom_map[i]] for i in range(len(start_atoms))])

    # <<< PRZYWRÓCONY KROK 4: GLOBALNA ORIENTACJA CAŁEJ STRUKTURY >>>
    print("\n>>> Krok 4: Globalna orientacja całej struktury END <<<")
    prompt = f"Podaj 3 atomy kotwiczące ze struktury START do globalnej orientacji (numery 1..N): "
    global_anchor_indices = get_anchor_indices(prompt, len(start_atoms), num_expected=3)
    
    # Dopasuj całą POSORTOWANĄ strukturę 'end' do struktury 'start'
    # Indeksy kotwiczące są te same, bo atomy są już w tej samej kolejności
    globally_aligned_end_coords = align_coords_3_atoms(start_coords, sorted_end_coords, global_anchor_indices, global_anchor_indices)
    print("Struktura END została globalnie dopasowana do orientacji struktury START.")

    # Krok 5: Zapis plików do weryfikacji
    print("\n>>> Krok 5: Zapis plików `..._align.xyz` do weryfikacji <<<")
    start_align_file = f"{Path(start_file_in).stem}_align.xyz"
    write_xyz(start_align_file, start_atoms, start_coords, f"Aligned reference | {start_comment}")

    end_align_file = f"{Path(end_file_in).stem}_align.xyz"
    write_xyz(end_align_file, sorted_end_atoms, globally_aligned_end_coords, f"Sorted and Globally Aligned | {end_comment}")
    print(f"Zapisano pliki do weryfikacji: '{start_align_file}' i '{end_align_file}'")

    # Krok 6: Ręczna korekta
    print("\n>>> Krok 6: Ręczna definicja finalnej kolejności atomów <<<")
    print("Sprawdź wizualnie pliki i przygotuj docelową kolejność atomów w pliku END.")
    choice = input("\nCzy chcesz zdefiniować nową, niestandardową kolejność atomów w pliku END? [t/n]: ").lower()
    
    # Krok 7: Zapis finalnych plików
    if choice == 't':
        print("\n>>> Krok 7: Tworzenie i zapisywanie plików `..._final.xyz` <<<")
        # Jako bazę do przestawienia bierzemy posortowane atomy i globalnie dopasowane współrzędne
        final_atoms, final_coords = define_custom_order_with_ranges(sorted_end_atoms, globally_aligned_end_coords)
        
        start_final_file = f"{Path(start_file_in).stem}_final.xyz"
        write_xyz(start_final_file, start_atoms, start_coords, f"Final reference | {start_comment}")

        end_final_file = f"{Path(end_file_in).stem}_final.xyz"
        write_xyz(end_final_file, final_atoms, final_coords, f"Final, custom order | {end_comment}")
        
        print(f"\n✅ Gotowe! Użyj plików '{start_final_file}' i '{end_final_file}'.")
    else:
        print(f"\n✅ Gotowe! Ostatecznymi plikami są '{start_align_file}' i '{end_align_file}'.")

if __name__ == "__main__":
    main()
