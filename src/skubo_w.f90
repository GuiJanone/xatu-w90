!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine skubo_w(nR,norb,norb_ex,nv_ex,nc_ex,nv,Rvec,R,B,hhop,shop,npointstotal,rkx, &
rky,rkz,fk_ex,ldfk,e_ex,eigval_stack,eigvec_stack,eigval_qp_stack,nkmesh)
  implicit real*8 (a-h,o-z)
  ! nkmesh: points of the full BZ mesh, which weights the BZ sums. It exceeds npointstotal
  ! with a submesh, whose points keep the full-mesh spacing but cover only part of the BZ

  !out of subroutine arrays
  dimension Rvec(nR,3)
  dimension R(3,3)
  dimension hhop(norb,norb,nR)
  dimension shop(norb,norb,nR)
  dimension rkx(npointstotal)
  dimension rky(npointstotal)
  dimension rkz(npointstotal)
  integer ldfk
  dimension fk_ex(ldfk,norb_ex) ! leading dim = full BSE dim, columns = computed states
  dimension e_ex(norb_ex)
  ! dimension B(norb,3
  dimension B(nR, norb*norb, 3)
  dimension rhop(3,nR,norb,norb)
  complex*16 B, rhop
  dimension eigval_stack(nv_ex + nc_ex,npointstotal) ! eigenvalues of H, for the velocities
  dimension eigval_qp_stack(nv_ex + nc_ex,npointstotal) ! with the scissor, for the transition energies
  dimension eigvec_stack(norb,nv_ex + nc_ex,npointstotal)

  !sp and exciton variables
  allocatable hk_ev(:,:)
  allocatable e(:)
  allocatable vme(:,:,:,:)
  allocatable sigma_w_sp(:,:,:)
  allocatable sigma_w_sp_local(:,:,:)   ! thread-local accumulator

  !exciton arrays
  allocatable vme_ex(:,:,:)
  allocatable wp(:)
  allocatable skubo_ex_int(:,:,:)
  allocatable sigma_w_ex(:,:,:)

  complex*16 hhop
  complex*16 fk_ex
  complex*16 eigvec_stack
  complex*16 hk_ev
  complex*16 vme
  complex*16 vme_ex
  complex*16 skubo_ex_int
  complex*16 sigma_w_sp
  complex*16 sigma_w_sp_local
  complex*16 sigma_w_ex

  character(100) type_broad
  character(100) file_name_sp
  character(100) file_name_ex
  character(100) file_name_sp_imag
  character(100) file_name_ex_imag
  character(len=:), allocatable :: file_name_strength
  logical :: do_kubo  ! flag: do Kubo calculation only if input exists
  integer :: p_dot


  pi=acos(-1.0d0)

  nbands = nv_ex + nc_ex

  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  !Here we work in atomic units
  Rvec=Rvec/0.52917721067121d0
  B=B/0.52917721067121d0
  R=R/0.52917721067121d0
  hhop=hhop/27.211385d0
  rkx=rkx*0.52917721067121d0
  rky=rky*0.52917721067121d0
  rkz=rkz*0.52917721067121d0
  e_ex=e_ex/27.211385d0
  eigval_stack=eigval_stack/27.211385d0
  eigval_qp_stack=eigval_qp_stack/27.211385d0

  ! volume formula depends on the dimensionality of the unit cell 
  ! for 1D, we have the magnitude of the vector (we take the magnitude of the three vectors just to be safe)
  ! for 2D, we have the crossproduct (as before, but now allowing for yz or xz -oriented lattices)
  ! for 3D, we have the triple product dot(z,cross(x,y))
  ! this is checked by checking the norm of rkx/rky/rkz to determine how many directions are defined in k


  if ( (NORM2(rkx) == 0 .and. NORM2(rky) == 0) .or. &
        (NORM2(rky) == 0 .and. NORM2(rkz) == 0) .or. &
        (NORM2(rkx) == 0 .and. NORM2(rkz) == 0) ) then
    vcell=sqrt(R(1,1)**2+R(1,2)**2+R(1,3)**2+R(2,1)**2+R(2,2)**2+R(2,3)**2+R(3,1)**2+R(3,2)**2+R(3,3)**2)
  else if ( ( NORM2(rkz) == 0 .neqv. NORM2(rky) == 0) .or. &
            (NORM2(rkx) == 0 .neqv. NORM2(rky) == 0) ) then
    if (NORM2(rkx) == 0) then
      call crossproduct(R(3,1),R(3,2),R(3,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    else if (NORM2(rky) == 0) then
      call crossproduct(R(1,1),R(1,2),R(1,3),R(3,1),R(3,2),R(3,3),cx,cy,cz)
    else
      call crossproduct(R(1,1),R(1,2),R(1,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    endif
    vcell=sqrt(cx**2+cy**2+cz**2)
  else
    call crossproduct(R(1,1),R(1,2),R(1,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    vcell=abs(R(3,1)*cx+R(3,2)*cy+R(3,3)*cz)
  endif

  !call fill_nRvec(nR,R,Rvec,nRvec)
  !get printing parameters
  call get_kubo_parameters(w0,wrange,nw,eta,type_broad, &
  file_name_sp,file_name_ex)

  !flag indicates whether we actually read parameters
  do_kubo = (nw .gt. 0)
  if (.not. do_kubo) then
    write(*,*) 'Notice: kubo input missing or empty -- conductivity routines will be skipped'
  endif
  if (do_kubo) then
    eta = eta/27.211385d0
  end if

  ! allocate the vme array unconditionally – used by the exciton routine
  allocate (vme(npointstotal,3,nbands,nbands))
  
  !exciton arrays (only the part needed for oscillator strengths)
  norb_ex_band=nv_ex*nc_ex !number of electron-hole pairs per k-point
  norb_ex_cut=norb_ex  !total number of optical transitions

  allocate (vme_ex(3,norb_ex_cut,2))
  vme_ex=0.0d0

  !calculate exciton oscillator strengths regardless of Kubo input
  call exciton_oscillator_strength(nR,norb,norb_ex,nv_ex,nc_ex,nv,Rvec,R,B,hhop,shop,npointstotal,rkx, &
                                  rky,rkz,fk_ex,ldfk,e_ex,eigval_stack,eigvec_stack,eigval_qp_stack,vme,vme_ex,.false.)

  if (do_kubo) then
    ! -- arrays needed for conductivity evaluation
    allocate (wp(nw))
    allocate (sigma_w_sp(3,3,nw))
    allocate (hk_ev(norb,nbands))
    allocate (e(nbands))
    wp=0.0d0
    wn_sp=0.0d0
    sigma_w_sp=0.0d0
    do i=1,nw
      wp(i)=(w0+wrange/dble(nw)*dble(i-1))/27.211385d0
    end do

    allocate (sigma_w_ex(3,3,nw))
    allocate (skubo_ex_int(3,3,norb_ex_cut))
    sigma_w_ex=0.0d0
    skubo_ex_int=0.0d0

    ! Obtain SP Kubo — parallelized over k-points.
    ! Each thread accumulates into its own sigma_w_sp_local, which is
    ! allocated inside the parallel region so every thread gets a private
    ! heap copy. After the loop the per-thread results are summed into
    ! sigma_w_sp inside a CRITICAL section, which is safe and cheap
    ! because it executes only once per thread (not once per k-point).
    !$OMP PARALLEL PRIVATE(e,sigma_w_sp_local)
    allocate(sigma_w_sp_local(3,3,nw))
    sigma_w_sp_local = 0.0d0

    !$OMP DO SCHEDULE(dynamic)
    do ibz=1,npointstotal
      e(:) = eigval_qp_stack(:, ibz)
      call get_kubo_intens(nv_ex,nkmesh,vcell,nbands,e,vme(ibz,:,:,:), &
                          nw,wp,sigma_w_sp_local,eta)
    end do
    !$OMP END DO NOWAIT

    ! One CRITICAL per thread — negligible synchronisation cost
    !$OMP CRITICAL
    sigma_w_sp = sigma_w_sp + sigma_w_sp_local
    !$OMP END CRITICAL

    deallocate(sigma_w_sp_local)
    !$OMP END PARALLEL

    ! Exciton Kubo oscillators. The 1/E_n form holds for excitations at E_n > 0 only: exact zero modes of
    ! the full BSE (e.g. Goldstone modes, reported at E = 0) and negative-energy modes of an unstable
    ! reference are left out, otherwise round-off oscillator strengths divided by 0 turn the spectrum to NaN.
    e_ex_min = 1.0d-6/27.211385d0
    nskip = 0
    do nn=1,norb_ex_cut
      if (e_ex(nn) .le. e_ex_min) then
        skubo_ex_int(:,:,nn) = 0.0d0
        nskip = nskip + 1
        cycle
      end if
      do nj=1,3
        do njp=1,3
          skubo_ex_int(nj,njp,nn)=pi/(dble(nkmesh)*vcell) &
          *conjg(vme_ex(nj,nn,1))*vme_ex(njp,nn,1)/e_ex(nn)
        end do
      end do
    end do
    if (nskip .gt. 0) then
      write(*,'(a,i0,a)') ' Note (absorption): ', nskip, &
        ' exciton state(s) with energy <= 1e-6 eV (zero or unstable modes) left out of the conductivity.'
    end if

    ! Apply broadening — parallelized over tensor components.
    ! Loop bounds are both fixed (1:3), so COLLAPSE(2) is safe here.
    !$OMP PARALLEL DO COLLAPSE(2) PRIVATE(ialphap) SCHEDULE(static)
    do ialpha=1,3
      do ialphap=1,3
        call broad_vector(type_broad,norb_ex_cut,e_ex,skubo_ex_int(ialpha,ialphap,:), &
        nw,wp,sigma_w_ex(ialpha,ialphap,:),eta)
      end do
    end do
    !$OMP END PARALLEL DO

    !write frequency dependent conductivity
    open(50,file=file_name_sp)
    open(60,file=file_name_ex)
    feps=1.0d0 ! doesn't make sense to re-set the flag at each loop step
    !feps=4.0d0*pi*1.0d0/137.035999084d0*100.0d0   !absorbance units
    !feps=4.0d0   !\sigma_0 units
    do iw=1,nw
      
      write(50,*) wp(iw)*27.211385d0, &
                  -realpart(feps*sigma_w_sp(1,1,iw)), &
                  -realpart(feps*sigma_w_sp(1,2,iw)), &
                  -realpart(feps*sigma_w_sp(1,3,iw)), &
                  -realpart(feps*sigma_w_sp(2,1,iw)), &
                  -realpart(feps*sigma_w_sp(2,2,iw)), &
                  -realpart(feps*sigma_w_sp(2,3,iw)), &
                  -realpart(feps*sigma_w_sp(3,1,iw)), &
                  -realpart(feps*sigma_w_sp(3,2,iw)), &
                  -realpart(feps*sigma_w_sp(3,3,iw))
      write(60,*) wp(iw)*27.211385d0, &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,1,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,2,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,3,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,1,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,2,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,3,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,1,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,2,iw)), &
                  realpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,3,iw))
    end do
    close(50)
    close(60)
  endif


  ! Oscillator strength: append name to exciton spectra
  ! assume file_name_ex has been set, e.g. 'some_file.dat'
  p_dot = scan(file_name_ex, '.', .true.)
  if (p_dot == 0) then
    file_name_sp_imag = trim(file_name_sp)//'_imag'
    file_name_ex_imag = trim(file_name_ex)//'_imag'
  else
    file_name_sp_imag = file_name_sp(:p_dot-1)//'_imag'//file_name_sp(p_dot:)
    file_name_ex_imag = file_name_ex(:p_dot-1)//'_imag'//file_name_ex(p_dot:)
  endif

  !write imaginary part of frequency dependent conductivity
  open(50,file=file_name_sp_imag)
  open(60,file=file_name_ex_imag)

  !no need to set feps at every step of the loop lol
  feps=1.0d0
  !feps=4.0d0*pi*1.0d0/137.035999084d0*100.0d0   !absorbance units
  !feps=4.0d0   !\sigma_0 units
  do iw=1,nw
    write(50,*) wp(iw)*27.211385d0, &
                -imagpart(feps*sigma_w_sp(1,1,iw)), &
                -imagpart(feps*sigma_w_sp(1,2,iw)), &
                -imagpart(feps*sigma_w_sp(1,3,iw)), &
                -imagpart(feps*sigma_w_sp(2,1,iw)), &
                -imagpart(feps*sigma_w_sp(2,2,iw)), &
                -imagpart(feps*sigma_w_sp(2,3,iw)), &
                -imagpart(feps*sigma_w_sp(3,1,iw)), &
                -imagpart(feps*sigma_w_sp(3,2,iw)), &
                -imagpart(feps*sigma_w_sp(3,3,iw))
    write(60,*) wp(iw)*27.211385d0, &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,1,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,2,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(1,3,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,1,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,2,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(2,3,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,1,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,2,iw)), &
                imagpart(complex(0.0d0,-1.0d0)*feps*sigma_w_ex(3,3,iw))
  end do
  close(50)
  close(60)

  ! Oscillator strength: append name to exciton spectra
  ! assume file_name_ex has been set, e.g. 'some_file.dat'
  p_dot = scan(file_name_ex, '.', .true.) ! find first “.” from the right
  if (p_dot == 0) then
    ! no “.” found, just append
    file_name_strength = trim(file_name_ex)//'_osc'
  else
    ! insert '_strength' before the dot
    file_name_strength = file_name_ex(:p_dot-1)//'_osc'//file_name_ex(p_dot:)
  endif

  ! write exciton oscillator strengths to a separate file
  open(unit=70, file=file_name_strength)
  do iex=1,norb_ex_cut
    write(70,*) e_ex(iex)*27.211385d0, &
                realpart(vme_ex(1,iex,1)), imagpart(vme_ex(1,iex,1)), &
                realpart(vme_ex(2,iex,1)), imagpart(vme_ex(2,iex,1)), &
                realpart(vme_ex(3,iex,1)), imagpart(vme_ex(3,iex,1))
  end do
  close(70)

  return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine exciton_oscillator_strength(nR,norb,norb_ex,nv_ex,nc_ex,nv,Rvec,R,B,hhop,shop,npointstotal,rkx, &
  rky,rkz,fk_ex,ldfk,e_ex,eigval_stack,eigvec_stack,eigval_qp_stack,vme,vme_ex,convert_to_au)
  implicit real*8 (a-h,o-z)

  !out of subroutine arrays
  dimension Rvec(nR,3)
  dimension R(3,3)
  dimension hhop(norb,norb,nR)
  dimension shop(norb,norb,nR)
  dimension rkx(npointstotal)
  dimension rky(npointstotal)
  dimension rkz(npointstotal)
  integer ldfk
  integer :: dimX
  logical :: has_y_block
  dimension fk_ex(ldfk,norb_ex)
  dimension e_ex(norb_ex)
  dimension B(nR, norb*norb, 3)
  dimension rhop(3,nR,norb,norb)
  complex*16 B, rhop
  dimension eigval_stack(nv_ex + nc_ex,npointstotal) ! eigenvalues of H, for the velocities
  dimension eigval_qp_stack(nv_ex + nc_ex,npointstotal) ! with the scissor
  dimension eigvec_stack(norb,nv_ex + nc_ex,npointstotal)
  dimension vme_ex(3,norb_ex,2)
  dimension vme(npointstotal,3,nv_ex + nc_ex,nv_ex + nc_ex)

  !sp and exciton variables
  allocatable sderhop(:,:,:,:)
  allocatable hderhop(:,:,:,:)
  allocatable hkernel(:,:)
  allocatable skernel(:,:)
  allocatable hderkernel(:,:,:)
  allocatable sderkernel(:,:,:)
  allocatable akernel(:,:,:)
  allocatable pgaugekernel(:,:,:)
  allocatable hk_ev(:,:)
  allocatable e(:)
  allocatable pgauge(:,:,:)
  allocatable vjseudoa(:,:,:)
  allocatable vjseudob(:,:,:)

  complex*16 hhop
  complex*16 sderhop
  complex*16 hderhop
  complex*16 fk_ex
  complex*16 eigvec_stack
  complex*16 hkernel
  complex*16 skernel
  complex*16 hderkernel
  complex*16 sderkernel
  complex*16 akernel
  complex*16 pgaugekernel
  complex*16 hk_ev
  complex*16 pgauge
  complex*16 vjseudoa
  complex*16 vjseudob
  complex*16 vme
  complex*16 vme_ex

  logical convert_to_au

  if (convert_to_au) then
    Rvec=Rvec/0.52917721067121d0
    B=B/0.52917721067121d0
    R=R/0.52917721067121d0
    hhop=hhop/27.211385d0
    rkx=rkx*0.52917721067121d0
    rky=rky*0.52917721067121d0
    rkz=rkz*0.52917721067121d0
    e_ex=e_ex/27.211385d0
    eigval_stack=eigval_stack/27.211385d0
    eigval_qp_stack=eigval_qp_stack/27.211385d0
  end if

  nbands = nv_ex + nc_ex

  pi=acos(-1.0d0)
  !get unit cell volume
  ! volume formula depends on the dimensionality of the unit cell 
  ! for 1D, we have the magnitude of the vector (we take the magnitude of the three vectors just to be safe)
  ! for 2D, we have the crossproduct (as before, now allowing the lattice to also be oriented in the yz or xz planes)
  ! for 3D, we have the triple product dot(z,cross(x,y))
  ! this is checked by checking the norm of rkx/rky/rkz to determine how many directions are defined in k

  if ( (NORM2(rkx) == 0 .and. NORM2(rky) == 0) .or. &
       (NORM2(rky) == 0 .and. NORM2(rkz) == 0) .or. &
       (NORM2(rkx) == 0 .and. NORM2(rkz) == 0) ) then
    vcell=sqrt(R(1,1)**2+R(1,2)**2+R(1,3)**2+R(2,1)**2+R(2,2)**2+R(2,3)**2+R(3,1)**2+R(3,2)**2+R(3,3)**2)
  else if ( ( NORM2(rkz) == 0 .neqv. NORM2(rky) == 0) .or. &
            (NORM2(rkx) == 0 .neqv. NORM2(rky) == 0) ) then
    if (NORM2(rkx) == 0) then
      call crossproduct(R(3,1),R(3,2),R(3,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    else if (NORM2(rky) == 0) then
      call crossproduct(R(1,1),R(1,2),R(1,3),R(3,1),R(3,2),R(3,3),cx,cy,cz)
    else
      call crossproduct(R(1,1),R(1,2),R(1,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    endif
    vcell=sqrt(cx**2+cy**2+cz**2)
  else
    call crossproduct(R(1,1),R(1,2),R(1,3),R(2,1),R(2,2),R(2,3),cx,cy,cz)
    vcell=abs(R(3,1)*cx+R(3,2)*cy+R(3,3)*cz)
  endif

  allocate (sderhop(3,nR,norb,norb))
  allocate (hderhop(3,nR,norb,norb))

  norb_ex_band=nv_ex*nc_ex
  norb_ex_cut=norb_ex
  dimX = norb_ex_band*npointstotal
  has_y_block = (ldfk == 2*dimX)

  vme_ex=0.0d0

  rhop=0.0d0
  do i = 1, nR
    do j = 1, norb
      do k = 1, norb
        do l = 1, 3
          idx = (j-1) * norb + k  ! Flattened index
          rhop(l, i, j, k) = B(i, idx, l)
        end do
      end do
    end do
  end do
  
  !getting some SP variables
  call hoppings_observables_TB(norb,nR,Rvec,shop,hhop,rhop,sderhop,hderhop,NORM2(rkx),NORM2(rky),NORM2(rkz))

  ! ----------------------------------------------------------------
  ! BZ loop — parallelized over k-points.
  ! Each thread needs private copies of all k-local work arrays.
  ! vme(ibz,:,:,:) is written by exactly one thread (no race).
  ! vme_ex is accumulated — protected by CRITICAL.
  ! ----------------------------------------------------------------
  !$OMP PARALLEL DO &
  !$OMP PRIVATE(rkxp,rkyp,rkzp) &
  !$OMP PRIVATE(hkernel,skernel,sderkernel,hderkernel,akernel,pgaugekernel) &
  !$OMP PRIVATE(hk_ev,e,pgauge,vjseudoa,vjseudob) &
  !$OMP PRIVATE(nj,iex,ic,iv,j,jY,fscis) &
  !$OMP SHARED(vme,vme_ex,eigvec_stack,eigval_stack,eigval_qp_stack,fk_ex,sderhop,hderhop,rhop,shop,hhop,Rvec,rkx,rky,rkz) &
  !$OMP SCHEDULE(dynamic)
  do ibz=1,npointstotal
  
      !sp arrays
      allocate(hkernel(norb,norb))
      allocate(skernel(norb,norb))
      allocate(hderkernel(3,norb,norb))
      allocate(sderkernel(3,norb,norb))
      allocate(akernel(3,norb,norb))
      allocate(pgaugekernel(3,norb,norb))
      allocate(hk_ev(norb,nbands))
      allocate(e(nbands))
      allocate(pgauge(3,nbands,nbands))
      allocate(vjseudoa(3,nbands,nbands))
      allocate(vjseudob(3,nbands,nbands))

      rkxp=rkx(ibz)
      rkyp=rky(ibz)
      rkzp=rkz(ibz)

      hk_ev(:,:) = eigvec_stack(:,:,ibz)
      e(:)       = eigval_stack(:,ibz)

      call get_vme_kernels(rkxp,rkyp,rkzp,nR,Rvec,norb,hkernel,skernel,shop, &
      hhop,rhop,sderhop,hderhop,sderkernel,hderkernel,akernel,pgaugekernel)

      call get_eigen_vme(norb,nbands,skernel,hkernel,akernel,hderkernel, &
      pgaugekernel,hk_ev,e,pgauge,vjseudoa,vjseudob,vme(ibz,:,:,:), &
      NORM2(rkx),NORM2(rky),NORM2(rkz))

      ! Scissor: the interband velocity is i[H',r] with the scissored H', which rescales it by
      ! the ratio of the scissored to the bare transition energy (1 without scissor)
      do ic=nv_ex+1,nbands
        do iv=1,nv_ex
          fscis=(eigval_qp_stack(ic,ibz)-eigval_qp_stack(iv,ibz))/(e(ic)-e(iv))
          vme(ibz,:,iv,ic)=vme(ibz,:,iv,ic)*fscis
          vme(ibz,:,ic,iv)=vme(ibz,:,ic,iv)*fscis
        end do
      end do

      !$OMP CRITICAL
      do nj=1,3
        do iex=1,norb_ex_cut
          do ic=1,nc_ex
            do iv=1,nv_ex
              j = nc_ex*nv_ex*(ibz-1) + nv_ex*(ic-1) + iv
              vme_ex(nj,iex,1) = vme_ex(nj,iex,1) + fk_ex(j,iex)*vme(ibz,nj,iv,ic+nv_ex)
              vme_ex(nj,iex,2) = vme_ex(nj,iex,2) + fk_ex(j,iex)*vme(ibz,nj,ic+nv_ex,iv)
              if (has_y_block) then
                jY = dimX + j
                vme_ex(nj,iex,1) = vme_ex(nj,iex,1) + fk_ex(jY,iex)*vme(ibz,nj,ic+nv_ex,iv)
                vme_ex(nj,iex,2) = vme_ex(nj,iex,2) + fk_ex(jY,iex)*vme(ibz,nj,iv,ic+nv_ex)
              end if
            end do
          end do
        end do
      end do
      !$OMP END CRITICAL

      deallocate(hkernel,skernel,hderkernel,sderkernel,akernel,pgaugekernel)
      deallocate(hk_ev,e,pgauge,vjseudoa,vjseudob)

  end do
  !$OMP END PARALLEL DO

  return
end


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!! Deprecated; Bravais lattice vectors are passed directly in cartesian coordinates (AJU 03-06-23)
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! subroutine fill_nRvec(nR,R,Rvec,nRvec)
! implicit real*8 (a-h,o-z)
! dimension R(3,3),Rvec(nR,3),nRvec(nR,3)
! nRvec=0
! do inR=1,nR
!   if (abs(Rvec(inR,3)).gt.0.1d0) then
!     nz=30
!   else
!     nz=0
!   end if
! end do
! 
! kcount=0
! do n3=-nz,nz
!   do n1=-30,30
!     do n2=-30,30
!       do inR=1,nR
!         Rx=n1*R(1,1)+n2*R(2,1)+n3*R(3,1)
!         Ry=n1*R(1,2)+n2*R(2,2)+n3*R(3,2)
!         Rz=n1*R(1,3)+n2*R(2,3)+n3*R(3,3)
!         d=sqrt((Rx-Rvec(inR,1))**2+(Ry-Rvec(inR,2))**2 &
!         +(Rz-Rvec(inR,3))**2)
!         if (d.lt.0.01d0) then
!           nRvec(inR,1)=n1
!           nRvec(inR,2)=n2
!           nRvec(inR,3)=n3
!           kcount=kcount+1
!           if (kcount.eq.nR) goto 88
!         end if
!       end do
!     end do
!   end do
! end do
! 88 continue
! 
! return
! end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine get_kubo_parameters(w0,wrange,nw,eta,type_broad, &
file_name_sp,file_name_ex)
implicit real*8 (a-h,o-z)

character(100) type_broad
character(100) file_name_sp
character(100) file_name_ex
logical :: exists_file


! make sure the input file exists before trying to read it
inquire(file='kubo_w.in', exist=exists_file)
if (.not. exists_file) then
  write(*,*) 'Warning: kubo_w.in not found, skipping Kubo conductivity'
  nw = 0
  w0 = 0.0d0
  wrange = 0.0d0
  eta = 0.0d0
  type_broad = 'lorentzian'
  file_name_sp = 'kubo_sp.dat'
  file_name_ex = 'kubo_ex.dat'
  return
endif
open(10,file='kubo_w.in')
read(10,*)
read(10,*) w0
read(10,*)
read(10,*) wrange
read(10,*)
read(10,*) nw
read(10,*)
read(10,*) eta
read(10,*)
read(10,*) type_broad
read(10,*)
read(10,*) file_name_sp
read(10,*) file_name_ex
close(10)

return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine hoppings_observables_TB(norb,nR,Rvec,shop,hhop, &
rhop,sderhop,hderhop,nrkx,nrky,nrkz)

implicit real*8 (a-h,o-z)
dimension Rvec(nR,3), rhop(3,nR,norb,norb)
dimension shop(norb,norb,nR),hhop(norb,norb,nR)
dimension sderhop(3,nR,norb,norb),hderhop(3,nR,norb,norb)

complex*16 hhop, rhop
complex*16 hderhop,sderhop
real*8 nrkx
real*8 nrky
real*8 nrkz

hderhop=0.0d0
sderhop=0.0d0

!$OMP PARALLEL DO &
!$OMP PRIVATE(ialpha,ialphap,Rx,Ry,Rz) &
!$OMP SHARED(hderhop,sderhop,hhop,shop,Rvec,rhop)
do iR=1,nR
  do ialpha=1,norb
    do ialphap=1,ialpha
    
      ! Lattice vector components. Along a non-periodic direction (z in a 2D crystal) the lattice
      ! component is 0, so dH/dk and dS/dk vanish there and the velocity along it comes entirely from the
      ! position matrix elements (akernel), i.e. i[H, r] with the full position operator
      ! (Quintela & Pedersen, PRB 107, 235416 (2023), Eq. 15). Substituting r(R) for R here added a
      ! spurious term i r(R) H(R), product element by element.
      Rx = Rvec(iR,1)
      Ry = Rvec(iR,2)
      Rz = Rvec(iR,3)

      hderhop(1,iR,ialpha,ialphap)=complex(0.0d0,Rx)*hhop(ialpha,ialphap,iR)
      hderhop(2,iR,ialpha,ialphap)=complex(0.0d0,Ry)*hhop(ialpha,ialphap,iR)
      hderhop(3,iR,ialpha,ialphap)=complex(0.0d0,Rz)*hhop(ialpha,ialphap,iR)

      sderhop(1,iR,ialpha,ialphap)=complex(0.0d0,Rx)*shop(ialpha,ialphap,iR)
      sderhop(2,iR,ialpha,ialphap)=complex(0.0d0,Ry)*shop(ialpha,ialphap,iR)
      sderhop(3,iR,ialpha,ialphap)=complex(0.0d0,Rz)*shop(ialpha,ialphap,iR)
    end do
  end do
end do
!$OMP END PARALLEL DO

return
end


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine get_vme_kernels(rkx,rky,rkz,nR,Rvec,norb, &
hkernel,skernel,shop,hhop,rhop,sderhop,hderhop,sderkernel,hderkernel,akernel, &
pgaugekernel)
implicit real*8 (a-h,o-z)

dimension Rvec(nR,3)
dimension shop(norb,norb,nR)
dimension hhop(norb,norb,nR)
dimension rhop(3,nR,norb,norb)
dimension sderhop(3,nR,norb,norb)
dimension hderhop(3,nR,norb,norb)
dimension hkernel(norb,norb)
dimension skernel(norb,norb)
dimension sderkernel(3,norb,norb)
dimension hderkernel(3,norb,norb)
dimension akernel(3,norb,norb)
dimension pgaugekernel(3,norb,norb)

complex*16 hhop, rhop
complex*16 hderhop,sderhop
complex*16 phase,factor,hkernel,skernel
complex*16 sderkernel,hderkernel,akernel
complex*16 pgaugekernel
! Temporary scalar to hold sderkernel(nj,ialpha,ialphap) before it is
! overwritten when filling the conjugate (ialphap,ialpha) element.
complex*16 sderkernel_tmp

hkernel=0.0d0
hderkernel=0.0d0
skernel=0.0d0
sderkernel=0.0d0
akernel=0.0d0
pgaugekernel=0.0d0

! This routine is called inside the parallel BZ loop — keep serial here
! to avoid nested parallelism.
do ialpha=1,norb
  do ialphap=1,ialpha

    do iRp=1,nR
      Rx = merge(Rvec(iRp,1), 0.0d0, Rvec(iRp,1) /= 0.0)
      Ry = merge(Rvec(iRp,2), 0.0d0, Rvec(iRp,2) /= 0.0)
      Rz = merge(Rvec(iRp,3), 0.0d0, Rvec(iRp,3) /= 0.0)

      phase=complex(0.0d0,rkx*Rx+rky*Ry+rkz*Rz)
      factor=exp(phase)

      hkernel(ialpha,ialphap)=hkernel(ialpha,ialphap)+ &
      factor*hhop(ialpha,ialphap,iRp)
      skernel(ialpha,ialphap)=skernel(ialpha,ialphap)+ &
      factor*shop(ialpha,ialphap,iRp)

      do nj=1,3
        sderkernel(nj,ialpha,ialphap)=sderkernel(nj,ialpha,ialphap)+ &
        factor*sderhop(nj,iRp,ialpha,ialphap)

        hderkernel(nj,ialpha,ialphap)=hderkernel(nj,ialpha,ialphap)+ &
        factor*hderhop(nj,iRp,ialpha,ialphap)

        akernel(nj,ialpha,ialphap)=akernel(nj,ialpha,ialphap)+ &
        factor*(rhop(nj,iRp,ialpha,ialphap)+ &
        complex(0.0d0,1.0d0)*sderhop(nj,iRp,ialpha,ialphap))
      end do
    end do

    do nj=1,3
      pgaugekernel(nj,ialpha,ialphap)=hkernel(ialpha,ialphap)* &
      complex(0.0d0,1.0d0)* &
      (rhop(nj,1,ialphap,ialphap)-rhop(nj,1,ialpha,ialpha))
    end do

    ! Fill conjugate (ialphap, ialpha) elements.
    ! sderkernel_tmp must be saved BEFORE sderkernel(nj,ialpha,ialphap)
    ! is overwritten, because akernel needs the original value.
    ! Without the save, the nj==3 component of akernel reads a value
    ! that was already replaced by a previous nj iteration, producing
    ! a direction-dependent error that grows with the scissor correction.
    do nj=1,3
      sderkernel_tmp                 = sderkernel(nj,ialpha,ialphap)
      hkernel(ialphap,ialpha)        = conjg(hkernel(ialpha,ialphap))
      skernel(ialphap,ialpha)        = conjg(skernel(ialpha,ialphap))
      sderkernel(nj,ialphap,ialpha)  = conjg(sderkernel_tmp)
      hderkernel(nj,ialphap,ialpha)  = conjg(hderkernel(nj,ialpha,ialphap))
      akernel(nj,ialphap,ialpha)     = conjg(akernel(nj,ialpha,ialphap)) + &
                                       complex(0.0d0,1.0d0)*conjg(sderkernel_tmp)
      pgaugekernel(nj,ialphap,ialpha)= conjg(pgaugekernel(nj,ialpha,ialphap))
    end do

  end do
end do

return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine get_eigen_vme(norb,nbands,skernel, &
hkernel,akernel,hderkernel,pgaugekernel, &
hk_ev,e,pgauge,vjseudoa,vjseudob,vme,nrkx,nrky,nrkz)

implicit real*8 (a-h,o-z)

dimension skernel(norb,norb),hkernel(norb,norb)
dimension hderkernel(3,norb,norb)
dimension pgaugekernel(3,norb,norb),pgauge(3,nbands,nbands)
dimension hk_ev(norb,nbands),e(nbands)
dimension akernel(3,norb,norb)
dimension ecomplex(norb)
dimension vjseudoa(3,nbands,nbands),vjseudob(3,nbands,nbands),vme(3,nbands,nbands)

complex*16 ecomplex
complex*16 skernel,hkernel,akernel,hderkernel
complex*16 hk_ev,vjseudoa,vjseudob,vme,pgaugekernel,pgauge
real*8 nrkx
real*8 nrky
real*8 nrkz

complex*16 amu,amup

vme=0.0d0
vjseudoa=0.0d0
vjseudob=0.0d0
pgauge=0.0d0

! This routine is called inside the parallel BZ loop in
! exciton_oscillator_strength. Do NOT add OMP here to avoid
! nested parallelism — the BZ loop provides sufficient parallelism.
do nn=1,nbands
do nnp=1,nn
  !momentums and A and B term
  do ialpha=1,norb
  do ialphap=1,norb
    amu=hk_ev(ialpha,nn)
    amup=hk_ev(ialphap,nnp)
    do nj=1,3
      pgauge(nj,nn,nnp)=pgauge(nj,nn,nnp)+ &
      conjg(amu)*amup*pgaugekernel(nj,ialpha,ialphap)

      vjseudoa(nj,nn,nnp)=vjseudoa(nj,nn,nnp)+ &
      conjg(amu)*amup*hderkernel(nj,ialpha,ialphap)

      vjseudob(nj,nn,nnp)=vjseudob(nj,nn,nnp)+conjg(amu)*amup* &
      (e(nn)*akernel(nj,ialpha,ialphap)-e(nnp)*conjg(akernel(nj,ialphap,ialpha)))* &
      complex(0.0d0,1.0d0)
    end do
  end do
  end do

  do nj=1,3
    vme(nj,nn,nnp)=vjseudoa(nj,nn,nnp)+vjseudob(nj,nn,nnp)

    pgauge(nj,nnp,nn)=conjg(pgauge(nj,nn,nnp))
    vme(nj,nnp,nn)=conjg(vme(nj,nn,nnp))
    vjseudoa(nj,nnp,nn)=conjg(vjseudoa(nj,nn,nnp))
    vjseudob(nj,nnp,nn)=conjg(vjseudob(nj,nn,nnp))
  end do

end do
end do

return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine get_kubo_intens(nv,npointstotal,vcell,nbands,e,vme,nw,wp,sigma_w_sp,eta)
implicit real*8 (a-h,o-z)

dimension vme(3,nbands,nbands)
dimension wp(nw),sigma_w_sp(3,3,nw)
dimension e(nbands)

complex*16 vme,skubo,sigma_w_sp
pi=acos(-1.0d0)

! Called once per k-point from skubo_w (inside the OMP parallel region),
! so keep serial here to avoid nested parallelism.
do iw=1,nw
  do nn=1,nbands
    !fermi distribution
    if (nn.le.nv) then
      fnn=1.0d0
    else
      fnn=0.0d0
    end if
    do nnp=1,nbands
      if (nnp.le.nv) then
        fnnp=1.0d0
      else
        fnnp=0.0d0
      end if
      !DEDICE PREFACTOR WITH OCCUPATION
      if (abs(fnn-fnnp).lt.0.1d0) then
        factor1=0.0d0
      else
        factor1=(fnn-fnnp)/(e(nn)-e(nnp))
      end if
      !lorentzian broadening
      delta_nnp=1.0d0/pi*aimag(1.0d0/(wp(iw)-e(nn)+e(nnp)-complex(0.0d0,eta)))
      !exponential broadening
      !delta_nnp=1.0d0/eta*1.0d0/sqrt(2.0d0*pi)*exp(-0.5d0/(eta**2)*(wp(iw)-e(nn)+e(nnp))**2)
      
      !save oscillator stregths
      do nj=1,3
        do njp=1,3
          skubo=vme(nj,nn,nnp)*vme(njp,nnp,nn)
          sigma_w_sp(nj,njp,iw)=sigma_w_sp(nj,njp,iw)+ &
          pi/(dble(npointstotal)*vcell)*factor1*skubo*delta_nnp
        end do
      end do

    end do
  end do
end do

return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine broad_vector(type_broad,n,wn,fn,nw,wp,fw_c,eta)

implicit real*8 (a-h,o-z)

dimension wn(n),fn(n),fn_real(n),wp(nw),fw_c(nw)
complex*16 fw_c,fn, rbroad
character(100) type_broad
pi=acos(-1.0d0)

fw_c=0.0d0
do i=1,n
  fn_real(i) = REAL(fn(i))
end do

! Parallelized over frequency — independent iterations, no race condition.
! Called 9 times from skubo_w (outside the BZ parallel region) so
! parallelism here is useful.
!$OMP PARALLEL DO PRIVATE(inn,rbroad) SHARED(fw_c)
do i=1,nw
  do inn=1,n
    rbroad=1.0d0
    if (type_broad.eq.'lorentzian') then
      rbroad=1.0d0/pi * (1.0d0/(wp(i)-wn(inn)-complex(0.0d0,1.0d0)*eta))
    end if
    if (type_broad.eq.'gaussian') then
      rbroad=1.0d0/eta*1.0d0/sqrt(2.0d0*pi)*exp(-0.5d0/(eta**2)*(wp(i)-wn(inn))**2)
    end if
    if (type_broad.eq.'exponential') then
      rbroad=0.5d0/eta*exp(-abs(wp(i)-wn(inn))/eta)
    end if
    fw_c(i)=fw_c(i)+fn_real(inn)*rbroad
  end do
end do
!$OMP END PARALLEL DO

return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine crossproduct(ax,ay,az,bx,by,bz,cx,cy,cz)

implicit real*8 (a-h,o-z)
cx=ay*bz-az*by
cy=az*bx-ax*bz
cz=ax*by-ay*bx
return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!   NAME:         diagoz
!   INPUTS:       h matrix to diagonalize
!                 n dimension of h
!   OUTPUTS:      w; eigenvalues of h
!                 h;  gives eigenvectors by columns as output
!   DESCRIPTION:  this subroutine uses Lapack libraries to diagonalize
!                 an hermitian complex matrix.
!
!     Juan Jose Esteve-Paredes                28.11.2017
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
subroutine diagoz(n,w,h)
!finding the eigenvalues of a complex matrix using LAPACK
implicit real*8 (a-h,o-z)
!finding the eigenvalues of a complex matrix using LAPACK
dimension w(n)
complex*16 h(n,n),WORK(2*n)
dimension RWORK(3*n-2)
character*1 JOBZ,UPLO
!find the solution using the LAPACK routine ZGEEV
JOBZ='V'
UPLO='U'
LWORK=2*n
call zheev(JOBZ, UPLO, n, h, n, w, WORK, LWORK, RWORK, INFO)
return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!   NAME:         diagoz_arbg
!   INPUTS:       h matrix to diagonalize
!                 s overlap matrix
!                 n dimension of h
!   OUTPUTS:      w; eigenvalues of h
!                 h;  gives eigenvectors by columns as output
!   DESCRIPTION:  this subroutine uses Lapack libraries to diagonalize
!                 an arbitrary complex matrix generalized problem
!
!     Juan Jose Esteve-Paredes                24.04.2017
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

subroutine diagoz_arbg(n,w,s,h)
  !finding the eigenvalues of a complex matrix using LAPACK
  implicit real*8 (a-h,o-z)
  !declarations, notice double precision
  complex*16 h(n,n),s(n,n),w(n),VL(n,n),VR(n,n),WORK(200*n)
  complex*16 ALPHA(n),BETA(n)
  dimension RWORK(8*n),wreal(n)
  dimension ereal(n)
  integer INFO
  complex*16 haux(n,n),saux(n,n),ssuma

  saux=s
  haux=h
  !find the solution using the LAPACK routine ZGGEEV
  call zhegv( 1, 'V', 'U', n, h, n, s, n, wreal, WORK, 200*n, RWORK, INFO )

  do i=1,n
    w(i)=complex(wreal(i),0.0d0)
  end do
  !pause

  do k=1,n
    ssuma=0.0d0
    do i=1,n
      do j=1,n
        ssuma=ssuma+conjg(h(i,k))*h(j,k)*saux(i,j)
      end do
    end do
    snorma=sqrt(realpart(ssuma))
    h(:,k)=1.0d0/snorma*h(:,k)
    !if (k.eq.1) write(*,*) ssuma
  end do

  !write(*,*) 'Diagonalization=',INFO
  if (INFO.ne.0) then
    write(*,*) 'Bad diagonalization'
    write(*,*) 'Eigenvalues/ground state coefficients'
    do i=1,n
      write(*,*) wreal(i),h(i,1)
    end do
    open(91,file='h_matlab_real.dat')
    open(92,file='s_matlab_real.dat')
    open(93,file='h_matlab_imag.dat')
    open(94,file='s_matlab_imag.dat')
    do i=1,n
      write(91,*) (realpart(haux(i,j)), j=1,n)
      write(92,*) (realpart(saux(i,j)), j=1,n)
      write(93,*) (aimag(haux(i,j)), j=1,n)
      write(94,*) (aimag(saux(i,j)), j=1,n)
    end do
    close(91)
    close(92)
    close(93)
    close(94)
    !pause
  end if
  s=saux
  !do i=1,n
    !write(*,*) i,h(i,1),w(i)
  !end do
  !pause
    
  return
end

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!subroutine to order the complez eigenvalues and making them real
!it also orders the eigenvectors
subroutine order(n,ecomplex,e,hk)
  implicit real*8 (a-h,o-z)
  complex*16 ecomplex,hk,hkaux
  dimension ecomplex(n),e(n),eaux(n),hk(n,n),hkaux(n,n)

  hkaux=hk
  do i=1,n
    eaux(i)=realpart(ecomplex(i))
  end do

  do i=1,n
    imin=minloc(eaux,1)
    e(i)=eaux(imin)
    hk(:,i)=hkaux(:,imin)
    eaux(imin)=1.0d8
  end do

  return
end