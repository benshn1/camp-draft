# Camp Draft builder for SketchUp (works in SketchUp Make 2017, Ruby 2.2).
# Keep this file next to draft_payload.txt and reference_mesh.txt, then in Window > Ruby Console type:
#   load 'C:/full/path/to/build_draft.rb'
# Payload format (camp-sketchup-figures skill): name~mirror~pts~tris~lines~colors
#   pts = x,y,z;... in whole cm   tris = a,b,c,matIndex,visBits;... (bit0=ab bit1=bc bit2=ca)
#   lines = x1,y1,z1,x2,y2,z2;... (profile + exits, put in group "Profiles + exits")
m=Sketchup.active_model;dir=File.dirname(__FILE__)
s=File.read(File.join(dir,'draft_payload.txt'));m.start_operation('Build camp draft',true)
def cd_mt(m,n,c);x=m.materials[n]||m.materials.add(n);x.color=Sketchup::Color.new(*c);x;end
fig=m.active_entities.add_group;fig.name='Camp draft head';place=Geom::Transformation.new([0,0,0])
s.split('|').each{|ps|name,mir,pts,tris,lines,cols=ps.split('~',-1)
 mm=cols.split(';').map{|q|n,r,g,b=q.split(',');cd_mt(m,'Camp '+n,[r.to_i,g.to_i,b.to_i])}
 od=m.definitions[name];od.name=name+' old' if od;d=m.definitions.add(name);e=d.entities
 pp=pts.split(';').map{|q|x,y,z=q.split(',').map(&:to_i);Geom::Point3d.new(x.cm,y.cm,z.cm)}
 ix={};pp.each_with_index{|p,i|ix[p.to_a.map{|c|c.to_cm.round}]=i};vis={}
 tris.split(';').each{|q|a,b,c,mi,v=q.split(',').map(&:to_i)
  [[a,b],[b,c],[c,a]].each_with_index{|(i,j),k|vis[[i,j].sort]=1 if v[k]==1}
  begin;f=e.add_face(pp[a],pp[b],pp[c]);n=(pp[b]-pp[a])*(pp[c]-pp[a]);f.reverse! if f.normal%n<0
  f.material=mm[mi];f.back_material=mm[mi];rescue;end}
 e.grep(Sketchup::Edge).each{|g|a=ix[g.start.position.to_a.map{|c|c.to_cm.round}];b=ix[g.end.position.to_a.map{|c|c.to_cm.round}];g.hidden=true if a&&b&&!vis[[a,b].sort]}
 if lines&&lines.size>0;gl=e.add_group;gl.name='Profiles + exits'
  lines.split(';').each{|q|v=q.split(',').map(&:to_f);gl.entities.add_line(Geom::Point3d.new(v[0].cm,v[1].cm,v[2].cm),Geom::Point3d.new(v[3].cm,v[4].cm,v[5].cm)) rescue nil};end
 fig.entities.add_instance(d,place);fig.entities.add_instance(d,place*Geom::Transformation.scaling(-1,1,1)) if mir=='1'}
# the model itself (reference_mesh.txt: x,y,z;...~a,b,c;...), see-through, on its own layer
ref=File.join(dir,'reference_mesh.txt')
if File.exist?(ref)
 rp,rt=File.read(ref).split('~')
 pp=rp.split(';').map{|q|x,y,z=q.split(',').map(&:to_f);Geom::Point3d.new(x.cm,y.cm,z.cm)}
 tt=rt.split(';').map{|q|q.split(',').map(&:to_i)}
 pm=Geom::PolygonMesh.new(pp.size,tt.size);ids=pp.map{|p|pm.add_point(p)}
 tt.each{|a,b,c|begin;pm.add_polygon(ids[a],ids[b],ids[c]) unless ids[a]==ids[b]||ids[b]==ids[c]||ids[a]==ids[c];rescue;end}
 rm=cd_mt(m,'Camp reference',[150,165,175]);rm.alpha=0.35
 lay=m.layers['Camp reference']||m.layers.add('Camp reference')
 rg=m.active_entities.add_group;rg.name='Reference model';rg.layer=lay
 rg.entities.fill_from_mesh(pm,true,Geom::PolygonMesh::AUTO_SOFTEN|Geom::PolygonMesh::SMOOTH_SOFT_EDGES,rm,rm)
 puts 'Reference model built (layer "Camp reference" - hide it there).'
end
m.commit_operation
puts 'Camp draft built.'
