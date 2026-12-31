"""Check extra measured widths where B96 exceeds capacity."""
import lists,json
lists.WIDTH['spann']=(48,72,80,84,85,88)
lists.generate('spann',settings=(64,68,96))
(lists.OUT/'inputs.json').write_text(json.dumps(lists.sources,indent=2)+'\n')
