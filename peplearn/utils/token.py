"""Token presets."""
# Authors: Zilin Song.


# Default special tokens. ..........................................................................
CLS  = '[CLS]'
PAD  = '[PAD]'
MASK = '[MASKS]'


# Amino acid tokens and property classifications. ..................................................
AAS = {'A':  1, 
       'C':  2, 
       'D':  3, 
       'E':  4, 
       'F':  5, 
       'G':  6, 
       'H':  7, 
       'I':  8, 
       'K':  9, 
       'L': 10, 
       'M': 11, 
       'N': 12, 
       'P': 13, 
       'Q': 14, 
       'R': 15, 
       'S': 16, 
       'T': 17, 
       'V': 18, 
       'W': 19, 
       'Y': 20, }
"""Amino acids."""


AASrev = { 1: 'A', 
           2: 'C', 
           3: 'D', 
           4: 'E', 
           5: 'F', 
           6: 'G', 
           7: 'H', 
           8: 'I', 
           9: 'K', 
          10: 'L', 
          11: 'M', 
          12: 'N', 
          13: 'P', 
          14: 'Q', 
          15: 'R', 
          16: 'S', 
          17: 'T', 
          18: 'V', 
          19: 'W', 
          20: 'Y', 
          0: '', }
"""Amino acids - revised keys and values."""


AATYPE_POS_CHARGED = {AAS['A']: 0, 
                      AAS['C']: 0, 
                      AAS['D']: 0, 
                      AAS['E']: 0, 
                      AAS['F']: 0, 
                      AAS['G']: 0, 
                      AAS['H']: 1, 
                      AAS['I']: 0, 
                      AAS['K']: 1, 
                      AAS['L']: 0, 
                      AAS['M']: 0, 
                      AAS['N']: 0, 
                      AAS['P']: 0, 
                      AAS['Q']: 0, 
                      AAS['R']: 1, 
                      AAS['S']: 0, 
                      AAS['T']: 0, 
                      AAS['V']: 0, 
                      AAS['W']: 0, 
                      AAS['Y']: 0, }
"""Token-wise binary labels for if the AA is positively-charged."""


AATYPE_NEG_CHARGED = {AAS['A']: 0, 
                      AAS['C']: 0, 
                      AAS['D']: 1, 
                      AAS['E']: 1, 
                      AAS['F']: 0, 
                      AAS['G']: 0, 
                      AAS['H']: 0, 
                      AAS['I']: 0, 
                      AAS['K']: 0, 
                      AAS['L']: 0, 
                      AAS['M']: 0, 
                      AAS['N']: 0, 
                      AAS['P']: 0, 
                      AAS['Q']: 0, 
                      AAS['R']: 0, 
                      AAS['S']: 0, 
                      AAS['T']: 0, 
                      AAS['V']: 0, 
                      AAS['W']: 0, 
                      AAS['Y']: 0, }
"""Token-wise binary labels for if the AA is negatively-charged."""

AATYPE_HYDROPHOBIC = {AAS['A']: 1, 
                      AAS['C']: 0, 
                      AAS['D']: 0, 
                      AAS['E']: 0, 
                      AAS['F']: 1, 
                      AAS['G']: 0, 
                      AAS['H']: 0, 
                      AAS['I']: 1, 
                      AAS['K']: 0, 
                      AAS['L']: 1, 
                      AAS['M']: 1, 
                      AAS['N']: 0, 
                      AAS['P']: 0, 
                      AAS['Q']: 0, 
                      AAS['R']: 0, 
                      AAS['S']: 0, 
                      AAS['T']: 0, 
                      AAS['V']: 1, 
                      AAS['W']: 1, 
                      AAS['Y']: 0, }
"""Token-wise binary labels for if the AA is hydrophobic."""


AATYPE_ALIPHATIC = {AAS['A']: 1, 
                    AAS['C']: 0, 
                    AAS['D']: 0, 
                    AAS['E']: 0, 
                    AAS['F']: 0, 
                    AAS['G']: 0, 
                    AAS['H']: 0, 
                    AAS['I']: 1, 
                    AAS['K']: 0, 
                    AAS['L']: 1, 
                    AAS['M']: 0, 
                    AAS['N']: 0, 
                    AAS['P']: 0, 
                    AAS['Q']: 0, 
                    AAS['R']: 0, 
                    AAS['S']: 0, 
                    AAS['T']: 0, 
                    AAS['V']: 1, 
                    AAS['W']: 0, 
                    AAS['Y']: 0, }
"""Token-wise binary labels for if the AA is aliphatic."""


AATYPE_AROMATIC = {AAS['A']: 0, 
                   AAS['C']: 0, 
                   AAS['D']: 0, 
                   AAS['E']: 0, 
                   AAS['F']: 1, 
                   AAS['G']: 0, 
                   AAS['H']: 1, 
                   AAS['I']: 0, 
                   AAS['K']: 0, 
                   AAS['L']: 0, 
                   AAS['M']: 0, 
                   AAS['N']: 0, 
                   AAS['P']: 0, 
                   AAS['Q']: 0, 
                   AAS['R']: 0, 
                   AAS['S']: 0, 
                   AAS['T']: 0, 
                   AAS['V']: 0, 
                   AAS['W']: 1, 
                   AAS['Y']: 1, }
"""Token-wise binary labels for if the AA is aromatic."""


AATYPE_POLAR = {AAS['A']: 0,
                AAS['C']: 0,
                AAS['D']: 0,
                AAS['E']: 0,
                AAS['F']: 0,
                AAS['G']: 0,
                AAS['H']: 0,
                AAS['I']: 0,
                AAS['K']: 0,
                AAS['L']: 0,
                AAS['M']: 0,
                AAS['N']: 1,
                AAS['P']: 0,
                AAS['Q']: 1,
                AAS['R']: 0,
                AAS['S']: 1,
                AAS['T']: 1,
                AAS['V']: 0,
                AAS['W']: 0,
                AAS['Y']: 0, }
"""Token-wise binary labels for if the AA is neutral-polar."""


# N-terminal modifications. ........................................................................
NTERMINALS = {'C8'    :  1,
              'C12'   :  2,
              'C16'   :  3,
              'BIP'   :  4,
              'DIP'   :  5,
              'NAL'   :  6,
              'ATH'   :  7,
              'PYR'   :  8,
              'C3ring':  9,
              'C6ring': 10, }
"""N-terminals."""


NTERMINALSrev = { 1: 'C8'    ,
                  2: 'C12'   ,
                  3: 'C16'   ,
                  4: 'BIP'   ,
                  5: 'DIP'   ,
                  6: 'NAL'   ,
                  7: 'ATH'   ,
                  8: 'PYR'   ,
                  9: 'C3ring',
                 10: 'C6ring', }
"""N-terminals - reversed keys and values."""


NTERMINALTYPE_ALKANE_LINEAR = {NTERMINALS['C8'    ]: 1, 
                               NTERMINALS['C12'   ]: 1, 
                               NTERMINALS['C16'   ]: 1, 
                               NTERMINALS['BIP'   ]: 0, 
                               NTERMINALS['DIP'   ]: 0, 
                               NTERMINALS['NAL'   ]: 0, 
                               NTERMINALS['ATH'   ]: 0, 
                               NTERMINALS['PYR'   ]: 0, 
                               NTERMINALS['C3ring']: 0, 
                               NTERMINALS['C6ring']: 0, }
"""Token-wise binary labels for if the N-terminal is linear alkane."""


NTERMINALTYPE_AROMATIC_RING = {NTERMINALS['C8'    ]: 0, 
                               NTERMINALS['C12'   ]: 0, 
                               NTERMINALS['C16'   ]: 0, 
                               NTERMINALS['BIP'   ]: 1, 
                               NTERMINALS['DIP'   ]: 1, 
                               NTERMINALS['NAL'   ]: 1, 
                               NTERMINALS['ATH'   ]: 1, 
                               NTERMINALS['PYR'   ]: 1, 
                               NTERMINALS['C3ring']: 0, 
                               NTERMINALS['C6ring']: 0, }
"""Token-wise binary labels for if the N-terminal is aromatic ring."""


NTERMINALTYPE_ALKANE_CYCLO = {NTERMINALS['C8'    ]: 0, 
                              NTERMINALS['C12'   ]: 0, 
                              NTERMINALS['C16'   ]: 0, 
                              NTERMINALS['BIP'   ]: 0, 
                              NTERMINALS['DIP'   ]: 0, 
                              NTERMINALS['NAL'   ]: 0, 
                              NTERMINALS['ATH'   ]: 0, 
                              NTERMINALS['PYR'   ]: 0, 
                              NTERMINALS['C3ring']: 1, 
                              NTERMINALS['C6ring']: 1, }
"""Token-wise binary labels for if the N-terminal is cyclo alkane."""


# Helper functions. ................................................................................
def create_token_dict(tokens:   dict[str, int], 
                      add_cls:  bool = False,
                      add_mask: bool = False,
                      ) -> dict[str, int]:
  """Create a dictionary for all tokens.
  
    Args:
      tokens     (dict[str, int]): The token dictionary of token values (keys) and names (vals).
      token_cls  (bool, optional): Add the `[CLS]`  token to the tokens dictionary, default: False.
      token_mask (bool, optional): Add the `[MASK]` token to the tokens dictionary, default: False.
  """
  for i, (k, v) in enumerate(tokens.items()):
    assert v == (i+1), f'The value of the {i+1}-th token {k} should be {i+1}: got {v}.'
  tokens = {PAD: 0, **tokens}
  if add_cls:  tokens.update({CLS : len(tokens), })
  if add_mask: tokens.update({MASK: len(tokens), })
  return tokens