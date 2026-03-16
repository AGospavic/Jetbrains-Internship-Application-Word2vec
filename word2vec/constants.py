special_characters_to_change = ""
special_characters_to_remove = r"\"'\\/,.:;!?-*=()[]{}“”‘’_—"
special_characters_adjustment = {
    **{c : ' ' + c + ' ' for c in special_characters_to_change},
    **{c : '' for c in special_characters_to_remove},
    '   ' : ' ',
    '  ' : ' ',
    '\n\n\n' : '\n',
    '\n\n' : '\n'
}
datafile = "data.txt"
d = 20
epochs = 5
c = 2
lr = 0.01
negative_samples = 3